from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    # path('video/', views.video_feed, name='video_feed'),

    path('start/', views.start_recognition, name='start_recognition'),
    path('recognize/', views.recognize_face, name='recognize_face'),
    path('logs/', views.attendance_logs, name='attendance_logs'),
]
