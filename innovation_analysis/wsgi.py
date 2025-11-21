"""WSGI config for innovation_analysis project."""
import os

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'innovation_analysis.settings')

from django.core.wsgi import get_wsgi_application

application = get_wsgi_application()
