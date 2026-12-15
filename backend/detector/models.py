from django.contrib.auth.models import User
from django.db import models


class Analysis(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='analyses',
    )
    image = models.ImageField(upload_to='analysis/', null=True, blank=True)
    filename = models.CharField(max_length=255, blank=True, default='')
    image_format = models.CharField(max_length=20, blank=True, default='')
    image_width = models.PositiveIntegerField(default=0)
    image_height = models.PositiveIntegerField(default=0)
    is_forged = models.BooleanField()
    confidence = models.FloatField()
    analysis_mode = models.CharField(max_length=40, default='forensics_heuristic')
    model_version = models.CharField(max_length=64, default='forensics-v2')
    ela_score = models.FloatField(default=0.0)
    block_score = models.FloatField(default=0.0)
    noise_score = models.FloatField(default=0.0)
    cfa_score = models.FloatField(default=0.0)
    cnn_score = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"Analysis #{self.id} for {self.user.username} at {self.created_at}"
