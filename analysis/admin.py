from django.contrib import admin
from analysis.models import StudentRecord, MLModel, Prediction, Report, CommunicationLog, SystemConfiguration, SystemLog


@admin.register(StudentRecord)
class StudentRecordAdmin(admin.ModelAdmin):
    list_display = ('student_id', 'gpa', 'major', 'final_innovation_score', 'innovation_growth')
    list_filter = ('gender', 'major', 'year', 'teaching_style')
    search_fields = ('student_id', 'major')
    readonly_fields = ('student_id',)


@admin.register(MLModel)
class MLModelAdmin(admin.ModelAdmin):
    list_display = ('name', 'model_type', 'r2_score', 'is_active', 'training_status', 'created_at')
    list_filter = ('model_type', 'training_status', 'is_active', 'created_at')
    search_fields = ('name', 'description')
    readonly_fields = ('created_at', 'updated_at')


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('student_name', 'predicted_score', 'model_used', 'created_at')
    list_filter = ('model_used', 'created_at')
    search_fields = ('student_name', 'model_used__name')
    readonly_fields = ('created_at', 'input_data', 'recommendations')


@admin.register(Report)
class ReportAdmin(admin.ModelAdmin):
    list_display = ('title', 'report_type', 'created_by', 'created_at')
    list_filter = ('report_type', 'created_at')
    search_fields = ('title', 'created_by')
    readonly_fields = ('created_at', 'content')


@admin.register(CommunicationLog)
class CommunicationLogAdmin(admin.ModelAdmin):
    list_display = ('comm_type', 'recipient', 'status', 'created_at')
    list_filter = ('comm_type', 'status', 'created_at')
    search_fields = ('recipient', 'subject')
    readonly_fields = ('created_at', 'content')


@admin.register(SystemConfiguration)
class SystemConfigurationAdmin(admin.ModelAdmin):
    list_display = ('platform_name', 'platform_version', 'updated_at')
    readonly_fields = ('updated_at',)
    fieldsets = (
        ('General Settings', {
            'fields': ('platform_name', 'platform_version')
        }),
        ('Feature Flags', {
            'fields': ('enable_predictions', 'enable_reports', 'enable_exports', 'enable_model_training')
        }),
        ('Data Settings', {
            'fields': ('max_upload_size_mb', 'retention_days')
        }),
        ('Prediction Settings', {
            'fields': ('min_confidence_threshold', 'enable_confidence_intervals')
        }),
        ('Performance Settings', {
            'fields': ('cache_enabled', 'cache_timeout_seconds')
        }),
        ('Notification Settings', {
            'fields': ('enable_notifications', 'email_alerts_enabled')
        }),
    )


@admin.register(SystemLog)
class SystemLogAdmin(admin.ModelAdmin):
    list_display = ('level', 'component', 'message', 'created_at')
    list_filter = ('level', 'component', 'created_at')
    search_fields = ('message', 'component')
    readonly_fields = ('created_at', 'message', 'metadata', 'component', 'level')
    
    def has_add_permission(self, request):
        return False
    
    def has_delete_permission(self, request, obj=None):
        return False
