from rest_framework import viewsets, status
from rest_framework.response import Response
from employees.models import Employee, FaceData, AttendanceRecord
from employees.serializers import EmployeeSerializer, FaceDataSerializer, AttendanceSerializer

class EmployeeViewSet(viewsets.ModelViewSet):
    queryset = Employee.objects.all()
    serializer_class = EmployeeSerializer


class FaceDataViewSet(viewsets.ModelViewSet):
    queryset = FaceData.objects.all()
    serializer_class = FaceDataSerializer


class AttendanceViewSet(viewsets.ModelViewSet):
    queryset = AttendanceRecord.objects.all()
    serializer_class = AttendanceSerializer

    def create(self, request, *args, **kwargs):
        # Automatically create a timestamped attendance record
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        self.perform_create(serializer)
        return Response({"message": "Attendance recorded successfully", "data": serializer.data}, status=status.HTTP_201_CREATED)
