from django.db import models
from django.utils import timezone


class AttendanceLog(models.Model):
    """
    Stores face recognition attendance events with timestamps.
    """
    recognized_name = models.CharField(max_length=200, help_text="Name recognized from face_db image filename")
    timestamp = models.DateTimeField(default=timezone.now, db_index=True)
    recognition_confidence = models.FloatField(null=True, blank=True, help_text="Face recognition distance/confidence")
    image_path = models.CharField(max_length=500, blank=True, null=True, help_text="Path to the recognized face image")
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name = 'Attendance Log'
        verbose_name_plural = 'Attendance Logs'
        indexes = [
            models.Index(fields=['-timestamp']),
            models.Index(fields=['recognized_name', '-timestamp']),
        ]
    
    def __str__(self):
        return f"{self.recognized_name} - {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    
    @property
    def date(self):
        return self.timestamp.date()
    
    @property
    def time(self):
        return self.timestamp.time()
