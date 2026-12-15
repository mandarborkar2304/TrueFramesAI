"""
Production Dual-Stream CNN Architecture for Image Forgery Detection.

Combines:
1. Semantic RGB Backbone (EfficientNetB0 or ResNet50V2) with Global Avg + Max Pooling.
2. Forensic Noise & Compression Stream:
   - Fixed 5x5 SRM (Steganalysis Rich Model) high-pass noise filters on RGB input.
   - Concatenated with amplified Error Level Analysis (ELA) residual input.
   - Squeeze-and-Excitation (SE) channel attention over forensic feature maps.
3. Layer-normalized Fusion Head with label-smoothed binary output.
"""

from typing import Literal

import numpy as np

BackboneName = Literal['efficientnet_b0', 'resnet50v2']


def _srm_kernels() -> np.ndarray:
    """Return 3 canonical 5x5 SRM high-pass residual kernels shaped (5, 5, 3, 3)."""
    k1 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 2.0

    k2 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 4.0

    k3 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0

    # Broadcast each 5x5 kernel uniformly across the 3 RGB input channels -> (5, 5, 3, 3)
    stacked = np.stack([k1, k2, k3], axis=-1)  # (5, 5, 3)
    kernels = np.repeat(stacked[:, :, np.newaxis, :], 3, axis=2) / 3.0
    return kernels.astype(np.float32)


def build_dual_stream_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    backbone_name: BackboneName = 'efficientnet_b0',
    dropout_rate: float = 0.4,
    learning_rate: float = 1e-3,
):
    """Build and compile the dual-stream (RGB + SRM/ELA) Keras model."""
    import tensorflow as tf

    @tf.keras.saving.register_keras_serializable(package='TrueFrame')
    class SRMFilterLayer(tf.keras.layers.Layer):
        """Fixed Steganalysis Rich Model high-pass noise residual extractor."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.trainable = False
            self._kernel_tensor = tf.constant(_srm_kernels(), dtype=tf.float32)

        def call(self, inputs):
            # Inputs expected in [0, 1]; apply depthwise-like high-pass filters and clamp outliers.
            residual = tf.nn.conv2d(inputs, self._kernel_tensor, strides=1, padding='SAME')
            return tf.clip_by_value(residual, -3.0, 3.0)

        def get_config(self):
            return super().get_config()

    @tf.keras.saving.register_keras_serializable(package='TrueFrame')
    class SqueezeExciteBlock(tf.keras.layers.Layer):
        """Channel attention block weighting informative forensic feature maps."""

        def __init__(self, ratio: int = 8, **kwargs):
            super().__init__(**kwargs)
            self.ratio = ratio
            self.pool = None
            self.fc1 = None
            self.fc2 = None

        def build(self, input_shape_tensor):
            channels = int(input_shape_tensor[-1])
            reduced = max(4, channels // self.ratio)
            self.pool = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)
            self.fc1 = tf.keras.layers.Dense(reduced, activation='swish')
            self.fc2 = tf.keras.layers.Dense(channels, activation='sigmoid')

        def call(self, inputs):
            scale = self.pool(inputs)
            scale = self.fc1(scale)
            scale = self.fc2(scale)
            return inputs * scale

        def get_config(self):
            cfg = super().get_config()
            cfg.update({'ratio': self.ratio})
            return cfg

    rgb_input = tf.keras.Input(shape=input_shape, name='rgb_input')
    ela_input = tf.keras.Input(shape=input_shape, name='ela_input')

    # --- Stream A: Semantic RGB Backbone ---
    if backbone_name == 'efficientnet_b0':
        rgb_scaled = tf.keras.layers.Rescaling(255.0, name='effnet_scale')(rgb_input)
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape,
        )
        backbone_features = backbone(rgb_scaled, training=False)
    elif backbone_name == 'resnet50v2':
        rgb_scaled = tf.keras.layers.Rescaling(2.0, offset=-1.0, name='resnet_scale')(rgb_input)
        backbone = tf.keras.applications.ResNet50V2(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape,
        )
        backbone_features = backbone(rgb_scaled, training=False)
    else:
        raise ValueError(f'Unsupported backbone: {backbone_name}')

    backbone.trainable = False
    backbone._name = 'rgb_backbone'

    gap_rgb = tf.keras.layers.GlobalAveragePooling2D()(backbone_features)
    gmp_rgb = tf.keras.layers.GlobalMaxPooling2D()(backbone_features)
    rgb_embed = tf.keras.layers.Concatenate()([gap_rgb, gmp_rgb])
    rgb_embed = tf.keras.layers.Dense(256, activation='swish')(rgb_embed)

    # --- Stream B: Forensic Noise (SRM) + ELA Residual Branch ---
    srm_residuals = SRMFilterLayer(name='srm_highpass')(rgb_input)
    forensic_stack = tf.keras.layers.Concatenate(name='forensic_concat')([srm_residuals, ela_input])

    f = tf.keras.layers.Conv2D(32, 3, padding='same', activation='swish')(forensic_stack)
    f = tf.keras.layers.BatchNormalization()(f)
    f = tf.keras.layers.MaxPooling2D(2)(f)

    f = tf.keras.layers.Conv2D(64, 3, padding='same', activation='swish')(f)
    f = tf.keras.layers.BatchNormalization()(f)
    f = SqueezeExciteBlock(name='forensic_se_block')(f)
    f = tf.keras.layers.MaxPooling2D(2)(f)

    f = tf.keras.layers.Conv2D(128, 3, padding='same', activation='swish')(f)
    f = tf.keras.layers.BatchNormalization()(f)
    forensic_embed = tf.keras.layers.GlobalAveragePooling2D()(f)

    # --- Fusion & Classification Head ---
    fused = tf.keras.layers.Concatenate(name='stream_fusion')([rgb_embed, forensic_embed])
    fused = tf.keras.layers.LayerNormalization()(fused)
    fused = tf.keras.layers.Dropout(dropout_rate)(fused)
    fused = tf.keras.layers.Dense(256, activation='swish')(fused)
    fused = tf.keras.layers.Dropout(dropout_rate * 0.75)(fused)
    output = tf.keras.layers.Dense(1, activation='sigmoid', name='forgery_probability')(fused)

    model = tf.keras.Model(inputs=[rgb_input, ela_input], outputs=output, name='TrueFrameDualStream')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
    return model


def unfreeze_backbone_for_finetuning(
    model,
    unfreeze_last_n: int = 30,
    learning_rate: float = 1e-5,
) -> None:
    """Phase 2 helper: unfreeze top backbone layers (keeping BatchNorm frozen) for fine-tuning."""
    import tensorflow as tf

    backbone = model.get_layer('rgb_backbone')
    backbone.trainable = True

    total_layers = len(backbone.layers)
    cutoff = max(0, total_layers - unfreeze_last_n)
    for idx, layer in enumerate(backbone.layers):
        if idx < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
