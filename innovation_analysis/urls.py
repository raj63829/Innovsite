"""URL configuration for innovation_analysis project."""
from django.urls import path, include

urlpatterns = [
    path('', include('analysis.urls')),
]
