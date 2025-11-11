from rest_framework import serializers
from django.contrib.auth.models import User
from .models import Employee, FaceData, AttendanceRecord,EmployeeProfile

class EmployeeSerializer(serializers.ModelSerializer):
    class Meta:
        model = Employee
        fields = '__all__'


class FaceDataSerializer(serializers.ModelSerializer):
    class Meta:
        model = FaceData
        fields = '__all__'


class AttendanceSerializer(serializers.ModelSerializer):
    employee_name = serializers.CharField(source='employee.name', read_only=True)

    class Meta:
        model = AttendanceRecord
        fields = ['id', 'employee', 'employee_name', 'timestamp', 'status']

class EmployeeRegisterSerializer(serializers.ModelSerializer):
    face_image = serializers.CharField(write_only=True, required=False)

    class Meta:
        model = User
        fields = ['username', 'email', 'password', 'face_image']
        extra_kwargs = {'password': {'write_only': True}}

    def create(self, validated_data):
        from .models import EmployeeProfile
        import base64, cv2, numpy as np, face_recognition

        face_image = validated_data.pop('face_image', None)
        user = User.objects.create_user(**validated_data)
        profile = EmployeeProfile.objects.create(user=user)

        if face_image:
            # Decode base64 image
            image_data = base64.b64decode(face_image.split(',')[1])
            np_img = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            # Encode face
            encodings = face_recognition.face_encodings(img)
            if encodings:
                profile.face_encoding = np.array(encodings[0]).tobytes()
                profile.save()

        return user
