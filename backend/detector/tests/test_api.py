import base64
import io
import shutil
import tempfile
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from detector.models import Analysis


def _make_image_bytes(fmt: str = 'JPEG', mode: str = 'RGB', size: tuple[int, int] = (128, 128)) -> bytes:
    color = (120, 140, 160, 200) if 'A' in mode else (120, 140, 160)
    img = Image.new(mode, size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class ApiHardeningTests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp()
        self.client = APIClient()
        self.user_a = User.objects.create_user(
            username='a@example.com',
            email='a@example.com',
            password='StrongPassword123!',
        )
        self.user_b = User.objects.create_user(
            username='b@example.com',
            email='b@example.com',
            password='StrongPassword123!',
        )

    def tearDown(self):
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_health_and_csrf_endpoints(self):
        health = self.client.get('/api/health/')
        self.assertEqual(health.status_code, status.HTTP_200_OK)
        self.assertEqual(health.data['status'], 'ok')
        self.assertIn('model_version', health.data)

        csrf = self.client.get('/api/auth/csrf/')
        self.assertEqual(csrf.status_code, status.HTTP_200_OK)
        self.assertIn('csrftoken', csrf.cookies)

    def test_register_login_me_and_logout_flow(self):
        reg = self.client.post(
            '/api/auth/register/',
            {'email': 'newuser@example.com', 'password': 'VeryStrongPassword!99'},
            format='json',
        )
        self.assertEqual(reg.status_code, status.HTTP_201_CREATED)
        self.assertEqual(reg.data['user']['email'], 'newuser@example.com')

        me = self.client.get('/api/auth/me/')
        self.assertTrue(me.data['authenticated'])

        out = self.client.post('/api/auth/logout/')
        self.assertEqual(out.status_code, status.HTTP_200_OK)

        me_after = self.client.get('/api/auth/me/')
        self.assertFalse(me_after.data['authenticated'])

        bad_login = self.client.post(
            '/api/auth/login/',
            {'email': 'newuser@example.com', 'password': 'wrong'},
            format='json',
        )
        self.assertEqual(bad_login.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_guest_analysis_is_stateless_by_default(self):
        uploaded = SimpleUploadedFile('sample.png', _make_image_bytes(fmt='PNG', mode='RGBA'), content_type='image/png')
        response = self.client.post('/api/analysis/', {'image': uploaded}, format='multipart')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertFalse(response.data['persisted'])
        self.assertEqual(Analysis.objects.count(), 0)

    def test_rejects_oversized_and_invalid_uploads(self):
        with override_settings(MAX_UPLOAD_SIZE_BYTES=100):
            uploaded = SimpleUploadedFile('big.jpg', _make_image_bytes(fmt='JPEG'), content_type='image/jpeg')
            res = self.client.post('/api/analysis/', {'image': uploaded}, format='multipart')
            self.assertEqual(res.status_code, status.HTTP_400_BAD_REQUEST)

        bad_b64 = self.client.post('/api/analysis/', {'image': 'data:image/jpeg;base64,!!!invalid!!!'}, format='json')
        self.assertEqual(bad_b64.status_code, status.HTTP_400_BAD_REQUEST)

    def test_authenticated_persistence_and_per_user_isolation(self):
        with override_settings(MEDIA_ROOT=self.temp_media):
            self.client.force_authenticate(user=self.user_a)
            raw_b64 = base64.b64encode(_make_image_bytes(fmt='PNG', mode='RGBA')).decode('ascii')
            create_res = self.client.post(
                '/api/analysis/',
                {'image': f'data:image/png;base64,{raw_b64}', 'filename': 'test.png', 'save_to_history': True},
                format='json',
            )
            self.assertEqual(create_res.status_code, status.HTTP_201_CREATED)
            self.assertTrue(create_res.data['persisted'])
            record_id = create_res.data['id']

            list_a = self.client.get('/api/analysis/')
            self.assertEqual(len(list_a.data), 1)

            self.client.force_authenticate(user=self.user_b)
            self.assertEqual(len(self.client.get('/api/analysis/').data), 0)
            self.assertEqual(self.client.delete(f'/api/analysis/{record_id}/').status_code, status.HTTP_404_NOT_FOUND)

    def test_internal_error_sanitization(self):
        with patch('detector.views.get_detector') as mock_get:
            mock_get.return_value.analyze_image.side_effect = RuntimeError('internal path /secret/weights.keras')
            uploaded = SimpleUploadedFile('sample.jpg', _make_image_bytes(fmt='JPEG'), content_type='image/jpeg')
            res = self.client.post('/api/analysis/', {'image': uploaded}, format='multipart')
            self.assertEqual(res.status_code, status.HTTP_500_INTERNAL_SERVER_ERROR)
            self.assertNotIn('/secret/weights.keras', res.data['error'])
