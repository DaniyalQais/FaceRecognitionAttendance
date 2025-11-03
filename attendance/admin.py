from django.contrib import admin
from .models import AttendanceLog


@admin.register(AttendanceLog)
class AttendanceLogAdmin(admin.ModelAdmin):
    list_display = ('recognized_name', 'timestamp', 'recognition_confidence', 'date', 'time')
    list_filter = ('recognized_name', 'timestamp')
    search_fields = ('recognized_name',)
    readonly_fields = ('timestamp',)
    date_hierarchy = 'timestamp'
    ordering = ('-timestamp',)
    
    fieldsets = (
        ('Recognition Info', {
            'fields': ('recognized_name', 'timestamp', 'recognition_confidence')
        }),
        ('Additional Info', {
            'fields': ('image_path',),
            'classes': ('collapse',)
        }),
    )
