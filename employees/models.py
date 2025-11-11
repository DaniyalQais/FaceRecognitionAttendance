from django.db import models
from django.utils import timezone
from django.contrib.auth.models import User

class Employee(models.Model):
    name = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    designation = models.CharField(max_length=100, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class FaceData(models.Model):
    employee = models.OneToOneField(Employee, on_delete=models.CASCADE, related_name="face_data")
    image = models.ImageField(upload_to="faces/")
    encoding = models.JSONField(blank=True, null=True)

    def __str__(self):
        return f"Face data for {self.employee.name}"


class AttendanceRecord(models.Model):
    employee = models.ForeignKey(Employee, on_delete=models.CASCADE)
    timestamp = models.DateTimeField(default=timezone.now)
    status = models.CharField(max_length=10, choices=[("IN", "Check In"), ("OUT", "Check Out")])

    def __str__(self):
        return f"{self.employee.name} — {self.status} @ {self.timestamp.strftime('%Y-%m-%d %H:%M')}"

class EmployeeProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    face_encoding = models.BinaryField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.user.username