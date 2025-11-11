from rest_framework.routers import DefaultRouter
from .views import EmployeeViewSet, FaceDataViewSet, AttendanceViewSet
from employees.views import EmployeeViewSet
from .viewsets import FaceAuthViewSet
router = DefaultRouter()
router.register(r'employees', EmployeeViewSet)
router.register(r'faces', FaceDataViewSet)
router.register(r'attendance', AttendanceViewSet)
router.register(r'employees', EmployeeViewSet, basename='employee')
router.register(r'face-auth', FaceAuthViewSet, basename='face-auth')
router.register(r'face-data', FaceDataViewSet, basename='face-data')


urlpatterns = router.urls
