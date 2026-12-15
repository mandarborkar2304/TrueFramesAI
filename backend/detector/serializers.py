from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from rest_framework import serializers

from .models import Analysis


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ('id', 'username', 'email')


class RegisterSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(write_only=True, min_length=8)

    def validate_email(self, value: str) -> str:
        normalized = value.strip().lower()
        if User.objects.filter(username__iexact=normalized).exists() or User.objects.filter(
            email__iexact=normalized
        ).exists():
            raise serializers.ValidationError('An account with this email already exists.')
        return normalized

    def validate_password(self, value: str) -> str:
        validate_password(value)
        return value

    def create(self, validated_data: dict) -> User:
        email = validated_data['email']
        return User.objects.create_user(
            username=email,
            email=email,
            password=validated_data['password'],
        )


class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(write_only=True)


class AnalysisSerializer(serializers.ModelSerializer):
    image_url = serializers.SerializerMethodField()

    class Meta:
        model = Analysis
        fields = (
            'id',
            'filename',
            'image_format',
            'image_width',
            'image_height',
            'is_forged',
            'confidence',
            'analysis_mode',
            'model_version',
            'ela_score',
            'block_score',
            'noise_score',
            'cfa_score',
            'cnn_score',
            'image_url',
            'created_at',
        )
        read_only_fields = fields

    def get_image_url(self, obj: Analysis) -> str | None:
        if not obj.image:
            return None
        request = self.context.get('request')
        url = obj.image.url
        return request.build_absolute_uri(url) if request else url
