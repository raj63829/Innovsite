from django.urls import path
from . import views

app_name = 'analysis'

urlpatterns = [
    path('', views.main_dashboard, name='main_dashboard'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('upload/', views.upload_csv, name='upload'),
    path('training/', views.training_view, name='training'),
    path('predict/', views.predict_view_page, name='predict'),
    path('admin/', views.admin_dashboard, name='admin_dashboard'),
    path('admin/settings/', views.admin_settings, name='admin_settings'),
    path('admin/logs/', views.admin_system_logs, name='admin_logs'),
    path('api/dataset-info/', views.dataset_info, name='dataset_info'),
    path('api/models/', views.list_models, name='list_models'),
    path('api/models/train/', views.train_model_view, name='train_model'),
    path('api/models/<int:model_id>/', views.get_model_details, name='model_details'),
    path('api/models/<int:model_id>/delete/', views.delete_model, name='delete_model'),
    path('api/models/<int:model_id>/activate/', views.set_active_model, name='activate_model'),
    path('api/predict/', views.predict_view, name='predict_api'),
    path('api/predictions/', views.list_predictions, name='list_predictions'),
    path('api/predictions/<int:prediction_id>/', views.get_prediction, name='get_prediction'),
    path('api/active-model/', views.get_active_model_info, name='active_model'),
    path('api/reports/generate-summary/', views.generate_summary_report, name='gen_summary'),
    path('api/reports/generate-predictions/', views.generate_predictions_report, name='gen_predictions'),
    path('api/reports/generate-models/', views.generate_model_comparison_report, name='gen_models'),
    path('api/reports/', views.list_reports, name='list_reports'),
    path('api/reports/<int:report_id>/download/', views.download_report, name='download_report'),
    path('api/export/', views.export_data, name='export_data'),
    path('api/communication-logs/', views.get_communication_logs, name='comm_logs'),
    path('api/admin/stats/', views.get_system_stats, name='admin_stats'),
    path('api/admin/logs/', views.get_system_logs_api, name='admin_logs_api'),
    path('api/admin/cleanup/', views.cleanup_old_data, name='cleanup'),
    path('api/admin/health/', views.admin_health_check, name='health_check'),
]
