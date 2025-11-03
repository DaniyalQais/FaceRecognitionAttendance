from django.contrib import admin
from .models import Employee, FaceData, AttendanceRecord

admin.site.register(Employee)
admin.site.register(FaceData)
admin.site.register(AttendanceRecord)
