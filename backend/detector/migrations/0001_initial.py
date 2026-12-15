from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name='Analysis',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('image', models.ImageField(blank=True, null=True, upload_to='analysis/')),
                ('filename', models.CharField(blank=True, default='', max_length=255)),
                ('image_format', models.CharField(blank=True, default='', max_length=20)),
                ('image_width', models.PositiveIntegerField(default=0)),
                ('image_height', models.PositiveIntegerField(default=0)),
                ('is_forged', models.BooleanField()),
                ('confidence', models.FloatField()),
                ('analysis_mode', models.CharField(default='forensics_heuristic', max_length=40)),
                ('model_version', models.CharField(default='forensics-v2', max_length=64)),
                ('ela_score', models.FloatField(default=0.0)),
                ('block_score', models.FloatField(default=0.0)),
                ('noise_score', models.FloatField(default=0.0)),
                ('cfa_score', models.FloatField(default=0.0)),
                ('cnn_score', models.FloatField(blank=True, null=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                (
                    'user',
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name='analyses',
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]
