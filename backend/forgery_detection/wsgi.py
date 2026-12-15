"""WSGI config for forgery_detection project."""
import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'forgery_detection.settings')

application = get_wsgi_application()
