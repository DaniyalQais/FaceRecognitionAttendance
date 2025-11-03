from rest_framework.routers import DefaultRouter
from .views import EmployeeViewSet, FaceDataViewSet, AttendanceViewSet

router = DefaultRouter()
router.register(r'employees', EmployeeViewSet)
router.register(r'faces', FaceDataViewSet)
router.register(r'attendance', AttendanceViewSet)

urlpatterns = router.urls
