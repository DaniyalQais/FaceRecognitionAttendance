# api/views.py

from rest_framework import viewsets
from .models import EmployeeProfile
from .serializers import EmployeeRegisterSerializer

class EmployeeViewSet(viewsets.ModelViewSet):
    queryset = EmployeeProfile.objects.all()
    serializer_class = EmployeeRegisterSerializer

