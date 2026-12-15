import logging

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from rest_framework import mixins, permissions, status, viewsets
from rest_framework.response import Response
from rest_framework.views import APIView

from .ml import get_detector
from .models import Analysis
from .serializers import AnalysisSerializer, LoginSerializer, RegisterSerializer, UserSerializer
from .services import extract_image_bytes, parse_bool_flag, persist_analysis_record

logger = logging.getLogger(__name__)


class HealthCheckView(APIView):
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        detector = get_detector()
        return Response({
            'status': 'ok',
            'cnn_available': detector.has_trained_model,
            'dual_stream': detector.is_dual_stream,
            'model_version': detector.model_version,
            'analysis_mode': 'trained_cnn+forensics' if detector.has_trained_model else 'forensics_heuristic',
            'max_upload_bytes': getattr(settings, 'MAX_UPLOAD_SIZE_BYTES', 10 * 1024 * 1024),
        })


@method_decorator(ensure_csrf_cookie, name='dispatch')
class CsrfTokenView(APIView):
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        return Response({'detail': 'CSRF cookie set.'})


class RegisterView(APIView):
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        serializer = RegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        login(request, user)
        return Response({'user': UserSerializer(user).data}, status=status.HTTP_201_CREATED)


class LoginView(APIView):
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        email = serializer.validated_data['email'].strip().lower()
        password = serializer.validated_data['password']
        user = authenticate(request, username=email, password=password)
        if user is None:
            return Response(
                {'error': 'Invalid email or password.'},
                status=status.HTTP_401_UNAUTHORIZED,
            )
        login(request, user)
        return Response({'user': UserSerializer(user).data}, status=status.HTTP_200_OK)


class LogoutView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        logout(request)
        return Response({'detail': 'Logged out successfully.'}, status=status.HTTP_200_OK)


class CurrentUserView(APIView):
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        if request.user.is_authenticated:
            return Response({'authenticated': True, 'user': UserSerializer(request.user).data})
        return Response({'authenticated': False, 'user': None})


class AnalysisViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.DestroyModelMixin,
    viewsets.GenericViewSet,
):
    serializer_class = AnalysisSerializer

    def get_permissions(self):
        if self.action == 'create':
            return [permissions.AllowAny()]
        return [permissions.IsAuthenticated()]

    def get_queryset(self):
        if not self.request.user.is_authenticated:
            return Analysis.objects.none()
        return Analysis.objects.filter(user=self.request.user)

    def create(self, request, *args, **kwargs):
        try:
            image_bytes, filename = extract_image_bytes(request)
            detector = get_detector()
            result = detector.analyze_image(image_bytes)
        except ValueError as exc:
            return Response({'error': str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception:
            logger.exception('Unexpected failure while analyzing uploaded image')
            return Response(
                {'error': 'An internal error occurred while analyzing the image.'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        save_to_history = parse_bool_flag(request.data.get('save_to_history', False))
        persisted_record = None
        if save_to_history and request.user.is_authenticated:
            persisted_record = persist_analysis_record(
                user=request.user,
                filename=filename,
                image_bytes=image_bytes,
                result=result,
            )

        response_payload = {
            'id': persisted_record.id if persisted_record else None,
            'persisted': persisted_record is not None,
            'filename': filename,
            'created_at': persisted_record.created_at if persisted_record else None,
            'image_url': (
                request.build_absolute_uri(persisted_record.image.url)
                if persisted_record and persisted_record.image
                else None
            ),
            **result,
        }
        return Response(response_payload, status=status.HTTP_201_CREATED)
