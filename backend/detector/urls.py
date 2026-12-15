from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    AnalysisViewSet,
    CsrfTokenView,
    CurrentUserView,
    HealthCheckView,
    LoginView,
    LogoutView,
    RegisterView,
)

router = DefaultRouter()
router.register(r'analysis', AnalysisViewSet, basename='analysis')

urlpatterns = [
    path('health/', HealthCheckView.as_view(), name='health-check'),
    path('auth/csrf/', CsrfTokenView.as_view(), name='auth-csrf'),
    path('auth/register/', RegisterView.as_view(), name='auth-register'),
    path('auth/login/', LoginView.as_view(), name='auth-login'),
    path('auth/logout/', LogoutView.as_view(), name='auth-logout'),
    path('auth/me/', CurrentUserView.as_view(), name='auth-me'),
    path('', include(router.urls)),
]
