from django.db import models


class StudentRecord(models.Model):
    student_id = models.IntegerField(primary_key=True)
    age = models.IntegerField()
    gender = models.CharField(max_length=16)
    major = models.CharField(max_length=64)
    year = models.IntegerField()
    gpa = models.FloatField()
    prior_innovation_score = models.FloatField()
    teacher_id = models.IntegerField()
    class_size = models.IntegerField()
    teaching_style = models.CharField(max_length=32)
    use_of_tech = models.CharField(max_length=16)
    assessment_type = models.CharField(max_length=32)
    active_learning_freq_per_week = models.IntegerField()
    group_work = models.BooleanField()
    project_based_learning = models.BooleanField()
    teacher_experience_years = models.IntegerField()
    teacher_training_in_innovation = models.BooleanField()
    student_participation_score = models.FloatField()
    attendance_rate = models.FloatField()
    engagement_index = models.FloatField()
    final_innovation_score = models.FloatField()
    innovation_growth = models.FloatField()

    class Meta:
        app_label = 'analysis'

    def __str__(self):
        return f"Student {self.student_id} ({self.major})"


class MLModel(models.Model):
    MODEL_TYPES = [
        ('rf', 'Random Forest'),
        ('svm', 'Support Vector Machine'),
        ('nn', 'Neural Network'),
        ('gb', 'Gradient Boosting'),
        ('lr', 'Linear Regression'),
    ]
    
    name = models.CharField(max_length=100)
    model_type = models.CharField(max_length=10, choices=MODEL_TYPES)
    description = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    # Performance metrics
    r2_score = models.FloatField(null=True, blank=True)
    rmse = models.FloatField(null=True, blank=True)
    mae = models.FloatField(null=True, blank=True)
    
    # Hyperparameters stored as JSON
    hyperparameters = models.JSONField(default=dict, blank=True)
    
    # Selected features
    selected_features = models.JSONField(default=list, blank=True)
    
    # Model state
    is_active = models.BooleanField(default=False)
    training_status = models.CharField(
        max_length=20,
        choices=[
            ('pending', 'Pending'),
            ('training', 'Training'),
            ('completed', 'Completed'),
            ('failed', 'Failed'),
        ],
        default='pending'
    )
    
    class Meta:
        app_label = 'analysis'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} ({self.get_model_type_display()})"


class Prediction(models.Model):
    """Store prediction results and recommendations."""
    student_name = models.CharField(max_length=100)
    input_data = models.JSONField()
    predicted_score = models.FloatField()
    confidence_interval = models.JSONField(default=dict, blank=True)
    model_used = models.ForeignKey(MLModel, on_delete=models.SET_NULL, null=True, blank=True)
    recommendations = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        app_label = 'analysis'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Prediction for {self.student_name} - Score: {self.predicted_score:.2f}"


class Report(models.Model):
    """Store generated reports and their metadata."""
    REPORT_TYPES = [
        ('summary', 'Summary Report'),
        ('detailed', 'Detailed Analysis'),
        ('predictions', 'Prediction Summary'),
        ('model_comparison', 'Model Comparison'),
    ]
    
    title = models.CharField(max_length=200)
    report_type = models.CharField(max_length=20, choices=REPORT_TYPES)
    description = models.TextField(blank=True)
    content = models.JSONField()  # Store report data as JSON
    file_path = models.CharField(max_length=500, blank=True, null=True)  # Path to generated PDF
    created_at = models.DateTimeField(auto_now_add=True)
    created_by = models.CharField(max_length=100, default='System')
    
    class Meta:
        app_label = 'analysis'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.title} ({self.get_report_type_display()})"


class CommunicationLog(models.Model):
    """Log of all communications sent."""
    COMMUNICATION_TYPES = [
        ('email', 'Email'),
        ('notification', 'In-app Notification'),
        ('export', 'Data Export'),
    ]
    
    comm_type = models.CharField(max_length=20, choices=COMMUNICATION_TYPES)
    recipient = models.CharField(max_length=200)
    subject = models.CharField(max_length=300)
    content = models.TextField()
    status = models.CharField(
        max_length=20,
        choices=[
            ('pending', 'Pending'),
            ('sent', 'Sent'),
            ('failed', 'Failed'),
        ],
        default='pending'
    )
    related_report = models.ForeignKey(Report, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        app_label = 'analysis'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.get_comm_type_display()} to {self.recipient}"


class SystemConfiguration(models.Model):
    """System-wide configuration settings."""
    
    # General Settings
    platform_name = models.CharField(max_length=200, default='Innovation Analysis Platform')
    platform_version = models.CharField(max_length=50, default='1.0.0')
    
    # Feature Flags
    enable_predictions = models.BooleanField(default=True)
    enable_reports = models.BooleanField(default=True)
    enable_exports = models.BooleanField(default=True)
    enable_model_training = models.BooleanField(default=True)
    
    # Data Settings
    max_upload_size_mb = models.IntegerField(default=100)
    retention_days = models.IntegerField(default=365)
    
    # Prediction Settings
    min_confidence_threshold = models.FloatField(default=0.7)
    enable_confidence_intervals = models.BooleanField(default=True)
    
    # Performance Settings
    cache_enabled = models.BooleanField(default=True)
    cache_timeout_seconds = models.IntegerField(default=3600)
    
    # Notification Settings
    enable_notifications = models.BooleanField(default=True)
    email_alerts_enabled = models.BooleanField(default=False)
    
    # Last updated
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        app_label = 'analysis'
        verbose_name = 'System Configuration'
        verbose_name_plural = 'System Configurations'
    
    def __str__(self):
        return f"Configuration - v{self.platform_version}"


class SystemLog(models.Model):
    """Log important system events."""
    LOG_LEVELS = [
        ('info', 'Info'),
        ('warning', 'Warning'),
        ('error', 'Error'),
        ('critical', 'Critical'),
    ]
    
    level = models.CharField(max_length=20, choices=LOG_LEVELS)
    message = models.TextField()
    component = models.CharField(max_length=100)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        app_label = 'analysis'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['-created_at']),
            models.Index(fields=['level']),
        ]
    
    def __str__(self):
        return f"[{self.level.upper()}] {self.component}: {self.message[:50]}"
