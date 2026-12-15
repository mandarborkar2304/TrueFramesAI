from django.contrib import admin
from .models import Analysis


@admin.register(Analysis)
class AnalysisAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'filename', 'is_forged', 'confidence', 'analysis_mode', 'created_at')
    list_filter = ('is_forged', 'analysis_mode', 'created_at')
    search_fields = ('user__username', 'filename')
    readonly_fields = ('created_at',)
