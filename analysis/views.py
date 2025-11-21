from django.shortcuts import render
from django.http import JsonResponse, FileResponse
from django.views.decorators.http import require_http_methods
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import plotly.express as px
import plotly.offline as opy
import json
from pathlib import Path

from analysis.models import StudentRecord, MLModel, Prediction, Report, CommunicationLog, SystemLog, SystemConfiguration
from analysis.ml_engine import MLTrainer, PredictionEngine
from analysis.report_engine import ReportGenerator


def upload_csv(request):
    """Handle CSV file upload and data import."""
    if request.method == 'POST':
        if 'file' not in request.FILES:
            return JsonResponse({'error': 'No file provided'}, status=400)
        
        file = request.FILES['file']
        
        # Validate file extension
        if not file.name.endswith('.csv'):
            return JsonResponse({'error': 'Only CSV files are allowed'}, status=400)
        
        try:
            # Read the CSV file
            df = pd.read_csv(file)
            
            # Validate required columns
            required_columns = [
                'student_id', 'age', 'gender', 'major', 'year', 'gpa',
                'prior_innovation_score', 'teacher_id', 'class_size',
                'teaching_style', 'use_of_tech', 'assessment_type',
                'active_learning_freq_per_week', 'group_work',
                'project_based_learning', 'teacher_experience_years',
                'teacher_training_in_innovation', 'student_participation_score',
                'attendance_rate', 'engagement_index', 'final_innovation_score',
                'innovation_growth'
            ]
            
            missing_columns = set(required_columns) - set(df.columns)
            if missing_columns:
                return JsonResponse({
                    'error': f'Missing columns: {", ".join(missing_columns)}'
                }, status=400)
            
            records_preview = []
            errors = []
            
            for idx, (_, row) in enumerate(df.iterrows()):
                if idx >= 5:  # Preview only first 5 rows
                    break
                try:
                    record = {
                        'student_id': int(row['student_id']),
                        'age': int(row['age']),
                        'gender': str(row['gender']),
                        'major': str(row['major']),
                        'year': int(row['year']),
                        'gpa': float(row['gpa']),
                        'prior_innovation_score': float(row['prior_innovation_score']),
                        'final_innovation_score': float(row['final_innovation_score']),
                        'innovation_growth': float(row['innovation_growth']),
                    }
                    records_preview.append(record)
                except (ValueError, TypeError) as e:
                    errors.append(f'Row {idx + 1}: Invalid data format - {str(e)}')
            
            if errors:
                return JsonResponse({
                    'error': 'Data validation failed',
                    'details': errors
                }, status=400)
            
            # Clear existing records and import new data
            StudentRecord.objects.all().delete()
            
            objs = []
            for _, row in df.iterrows():
                try:
                    obj = StudentRecord(
                        student_id=int(row['student_id']),
                        age=int(row['age']),
                        gender=row['gender'],
                        major=row['major'],
                        year=int(row['year']),
                        gpa=float(row['gpa']),
                        prior_innovation_score=float(row['prior_innovation_score']),
                        teacher_id=int(row['teacher_id']),
                        class_size=int(row['class_size']),
                        teaching_style=row['teaching_style'],
                        use_of_tech=row['use_of_tech'],
                        assessment_type=row['assessment_type'],
                        active_learning_freq_per_week=int(row['active_learning_freq_per_week']),
                        group_work=bool(int(row['group_work'])),
                        project_based_learning=bool(int(row['project_based_learning'])),
                        teacher_experience_years=int(row['teacher_experience_years']),
                        teacher_training_in_innovation=bool(int(row['teacher_training_in_innovation'])),
                        student_participation_score=float(row['student_participation_score']),
                        attendance_rate=float(row['attendance_rate']),
                        engagement_index=float(row['engagement_index']),
                        final_innovation_score=float(row['final_innovation_score']),
                        innovation_growth=float(row['innovation_growth']),
                    )
                    objs.append(obj)
                except Exception as e:
                    return JsonResponse({
                        'error': f'Error processing row: {str(e)}'
                    }, status=400)
            
            StudentRecord.objects.bulk_create(objs, batch_size=500)
            
            return JsonResponse({
                'success': True,
                'message': f'Successfully imported {len(objs)} records',
                'record_count': len(objs),
                'preview': records_preview
            })
            
        except pd.errors.ParserError as e:
            return JsonResponse({
                'error': f'Invalid CSV format: {str(e)}'
            }, status=400)
        except Exception as e:
            return JsonResponse({
                'error': f'Error processing file: {str(e)}'
            }, status=400)
    
    # GET request - show upload page
    record_count = StudentRecord.objects.count()
    return render(request, 'analysis/upload.html', {
        'record_count': record_count
    })


def dataset_info(request):
    """Get dataset information and statistics."""
    try:
        records = StudentRecord.objects.all().values()
        if not records:
            return JsonResponse({
                'count': 0,
                'message': 'No data in database'
            })
        
        df = pd.DataFrame(list(records))
        
        stats = {
            'total_records': len(df),
            'avg_gpa': float(df['gpa'].mean()),
            'avg_innovation_score': float(df['final_innovation_score'].mean()),
            'avg_growth': float(df['innovation_growth'].mean()),
            'gender_distribution': df['gender'].value_counts().to_dict(),
            'major_distribution': df['major'].value_counts().head(5).to_dict(),
        }
        
        return JsonResponse(stats)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def dashboard(request):
    """Main dashboard view with multi-algorithm analysis and visualizations."""
    try:
        # Load data from database
        records = StudentRecord.objects.all().values()
        if not records:
            return render(request, 'analysis/dashboard.html', {
                'error': 'No data found. Please import CSV first using: python manage.py import_csv'
            })
        
        df = pd.DataFrame(list(records))
        
        # Define features and target
        features = [
            "gpa", "class_size", "active_learning_freq_per_week", "teacher_experience_years",
            "teacher_training_in_innovation", "student_participation_score",
            "attendance_rate", "engagement_index", "project_based_learning"
        ]
        target = "final_innovation_score"
        
        X = df[features]
        y = df[target]
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Define and train models
        models = {
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Support Vector Machine": SVR(kernel='rbf', C=100),
            "Neural Network": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
        }
        
        results = []
        feature_importance = None
        best_model = None
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            
            results.append({
                "model": name,
                "r2": f"{r2:.4f}",
                "rmse": f"{rmse:.4f}",
                "mae": f"{mae:.4f}",
                "r2_raw": r2
            })
            
            if name == "Random Forest":
                feature_importance = pd.DataFrame({
                    "feature": features,
                    "importance": model.feature_importances_
                }).sort_values(by="importance", ascending=False)
                best_model = model
        
        # Feature Importance Chart
        fig_imp = go.Figure([
            go.Bar(
                x=feature_importance["feature"],
                y=feature_importance["importance"],
                marker=dict(color='#0ea5e9'),
                name='Importance'
            )
        ])
        fig_imp.update_layout(
            title="Feature Importance Analysis (Random Forest)",
            xaxis_title="Feature",
            yaxis_title="Importance Score",
            hovermode='x',
            template='plotly_white',
            height=400
        )
        feature_plot = opy.plot(fig_imp, auto_open=False, output_type='div')
        
        # Innovation Growth Distribution
        fig_hist = go.Figure([
            go.Histogram(
                x=df["innovation_growth"],
                nbinsx=30,
                marker=dict(color='#8b5cf6'),
                name='Growth Distribution'
            )
        ])
        fig_hist.update_layout(
            title="Innovation Growth Distribution",
            xaxis_title="Growth Score",
            yaxis_title="Count",
            template='plotly_white',
            height=400
        )
        hist_plot = opy.plot(fig_hist, auto_open=False, output_type='div')
        
        # K-Means Clustering
        cluster_data = df[["engagement_index", "innovation_growth"]].dropna()
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_data["cluster"] = kmeans.fit_predict(cluster_data)
        
        fig_cluster = px.scatter(
            cluster_data,
            x="engagement_index",
            y="innovation_growth",
            color="cluster",
            title="Student Clusters: Engagement vs Innovation Growth",
            color_discrete_sequence=['#ec4899', '#f97316', '#06b6d4'],
            labels={
                "engagement_index": "Engagement Index",
                "innovation_growth": "Innovation Growth",
                "cluster": "Cluster"
            }
        )
        fig_cluster.update_traces(marker=dict(size=8, line=dict(width=1, color='#1f2937')))
        fig_cluster.update_layout(template='plotly_white', height=400)
        cluster_plot = opy.plot(fig_cluster, auto_open=False, output_type='div')
        
        # Teaching Style Impact
        teaching_impact = df.groupby('teaching_style').agg({
            'final_innovation_score': 'mean',
            'engagement_index': 'mean',
            'student_participation_score': 'mean'
        }).reset_index().sort_values('final_innovation_score', ascending=False)
        
        fig_teaching = go.Figure()
        fig_teaching.add_trace(go.Bar(
            x=teaching_impact['teaching_style'],
            y=teaching_impact['final_innovation_score'],
            name='Avg Innovation Score',
            marker=dict(color='#10b981')
        ))
        fig_teaching.update_layout(
            title="Teaching Style Impact on Innovation",
            xaxis_title="Teaching Style",
            yaxis_title="Average Innovation Score",
            template='plotly_white',
            height=400
        )
        teaching_plot = opy.plot(fig_teaching, auto_open=False, output_type='div')
        
        context = {
            'results': results,
            'feature_plot': feature_plot,
            'hist_plot': hist_plot,
            'cluster_plot': cluster_plot,
            'teaching_plot': teaching_plot,
            'total_records': len(df),
            'avg_innovation': f"{df['final_innovation_score'].mean():.2f}",
            'avg_growth': f"{df['innovation_growth'].mean():.2f}",
        }
        
        return render(request, 'analysis/dashboard.html', context)
        
    except Exception as e:
        return render(request, 'analysis/dashboard.html', {
            'error': f'Error processing data: {str(e)}'
        })


def list_models(request):
    """Get list of all trained models."""
    models = MLModel.objects.all().values(
        'id', 'name', 'model_type', 'created_at', 'r2_score', 
        'rmse', 'mae', 'training_status', 'is_active'
    )
    return JsonResponse({
        'models': list(models)
    })


def train_model_view(request):
    """Train a new ML model."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        data = json.loads(request.body)
        
        # Validate input
        required_fields = ['name', 'model_type', 'selected_features']
        if not all(field in data for field in required_fields):
            return JsonResponse({'error': 'Missing required fields'}, status=400)
        
        # Load data
        records = StudentRecord.objects.all().values()
        if not records:
            return JsonResponse({'error': 'No data available'}, status=400)
        
        df = pd.DataFrame(list(records))
        
        # Train model
        trainer = MLTrainer()
        hyperparams = data.get('hyperparameters')
        
        result = trainer.train_model(
            df,
            data['model_type'],
            data['selected_features'],
            hyperparameters=hyperparams
        )
        
        # Save to database
        model_obj = MLModel.objects.create(
            name=data['name'],
            model_type=data['model_type'],
            description=data.get('description', ''),
            r2_score=result['metrics']['r2'],
            rmse=result['metrics']['rmse'],
            mae=result['metrics']['mae'],
            hyperparameters=result['hyperparameters'],
            selected_features=result['selected_features'],
            training_status='completed'
        )
        
        # Save model file
        trainer.save_model(result['model'], data['name'], data['model_type'])
        
        return JsonResponse({
            'success': True,
            'model_id': model_obj.id,
            'metrics': result['metrics'],
            'feature_importance': result['feature_importance'],
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def get_model_details(request, model_id):
    """Get detailed information about a trained model."""
    try:
        model_obj = MLModel.objects.get(id=model_id)
        return JsonResponse({
            'id': model_obj.id,
            'name': model_obj.name,
            'model_type': model_obj.model_type,
            'created_at': model_obj.created_at.isoformat(),
            'r2_score': model_obj.r2_score,
            'rmse': model_obj.rmse,
            'mae': model_obj.mae,
            'hyperparameters': model_obj.hyperparameters,
            'selected_features': model_obj.selected_features,
            'training_status': model_obj.training_status,
            'is_active': model_obj.is_active,
        })
    except MLModel.DoesNotExist:
        return JsonResponse({'error': 'Model not found'}, status=404)


def delete_model(request, model_id):
    """Delete a trained model."""
    if request.method != 'DELETE':
        return JsonResponse({'error': 'DELETE required'}, status=400)
    
    try:
        model_obj = MLModel.objects.get(id=model_id)
        model_obj.delete()
        return JsonResponse({'success': True, 'message': 'Model deleted'})
    except MLModel.DoesNotExist:
        return JsonResponse({'error': 'Model not found'}, status=404)


def set_active_model(request, model_id):
    """Set a model as the active prediction model."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        # Deactivate all models
        MLModel.objects.all().update(is_active=False)
        
        # Activate selected model
        model_obj = MLModel.objects.get(id=model_id)
        model_obj.is_active = True
        model_obj.save()
        
        return JsonResponse({'success': True, 'message': 'Model activated'})
    except MLModel.DoesNotExist:
        return JsonResponse({'error': 'Model not found'}, status=404)


def predict_view(request):
    """Make a prediction using the active model."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        data = json.loads(request.body)
        
        # Get active model
        active_model = MLModel.objects.filter(is_active=True).first()
        if not active_model:
            return JsonResponse({'error': 'No active model available'}, status=400)
        
        # Make prediction
        engine = PredictionEngine(active_model)
        prediction_result = engine.predict(data['input_data'])
        
        # Load historical data for context
        records = StudentRecord.objects.all().values()
        df = pd.DataFrame(list(records)) if records else None
        
        # Generate recommendations
        recommendations = engine.generate_recommendations(
            data['input_data'],
            prediction_result['predicted_score'],
            df
        )
        
        # Save prediction to database
        pred_obj = Prediction.objects.create(
            student_name=data.get('student_name', 'Unknown'),
            input_data=data['input_data'],
            predicted_score=prediction_result['predicted_score'],
            confidence_interval=prediction_result.get('confidence_interval', {}),
            model_used=active_model,
            recommendations=recommendations
        )
        
        return JsonResponse({
            'success': True,
            'prediction_id': pred_obj.id,
            'predicted_score': prediction_result['predicted_score'],
            'confidence_interval': prediction_result.get('confidence_interval'),
            'recommendations': recommendations,
            'model_used': active_model.name,
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def get_prediction(request, prediction_id):
    """Get details of a past prediction."""
    try:
        pred = Prediction.objects.get(id=prediction_id)
        return JsonResponse({
            'id': pred.id,
            'student_name': pred.student_name,
            'predicted_score': pred.predicted_score,
            'input_data': pred.input_data,
            'recommendations': pred.recommendations,
            'model_used': pred.model_used.name if pred.model_used else None,
            'created_at': pred.created_at.isoformat(),
        })
    except Prediction.DoesNotExist:
        return JsonResponse({'error': 'Prediction not found'}, status=404)


def list_predictions(request):
    """Get list of all predictions."""
    predictions = Prediction.objects.all().values(
        'id', 'student_name', 'predicted_score', 'created_at', 'model_used__name'
    )[:50]
    return JsonResponse({
        'predictions': list(predictions)
    })


def get_active_model_info(request):
    """Get information about the active model."""
    try:
        active_model = MLModel.objects.filter(is_active=True).first()
        if not active_model:
            return JsonResponse({'error': 'No active model'}, status=404)
        
        return JsonResponse({
            'id': active_model.id,
            'name': active_model.name,
            'model_type': active_model.model_type,
            'r2_score': active_model.r2_score,
            'rmse': active_model.rmse,
            'mae': active_model.mae,
            'selected_features': active_model.selected_features,
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def main_dashboard(request):
    """Main dashboard page."""
    return render(request, 'analysis/main-dashboard.html')


def training_view(request):
    """Training page."""
    return render(request, 'analysis/training.html')


def predict_view_page(request):
    """Prediction page."""
    return render(request, 'analysis/predict.html')


def generate_summary_report(request):
    """Generate and return a summary report."""
    try:
        # Get dataset info
        records = StudentRecord.objects.all().values()
        if not records:
            return JsonResponse({'error': 'No data available'}, status=400)
        
        df = pd.DataFrame(list(records))
        dataset_stats = {
            'total_records': len(df),
            'avg_gpa': float(df['gpa'].mean()),
            'avg_innovation_score': float(df['final_innovation_score'].mean()),
            'avg_growth': float(df['innovation_growth'].mean()),
        }
        
        # Get active model info
        active_model = MLModel.objects.filter(is_active=True).first()
        model_info = {
            'name': active_model.name,
            'model_type': active_model.model_type,
            'r2_score': active_model.r2_score,
            'rmse': active_model.rmse,
            'mae': active_model.mae,
        } if active_model else None
        
        # Generate report
        generator = ReportGenerator()
        report_data = generator.generate_summary_report(dataset_stats, model_info)
        report_data['title'] = 'Innovation Analysis - Summary Report'
        
        # Save to database
        report_obj = Report.objects.create(
            title=report_data['title'],
            report_type='summary',
            content=report_data,
        )
        
        # Create PDF
        pdf_path = generator.create_pdf(report_data, f"summary_report_{report_obj.id}")
        report_obj.file_path = pdf_path
        report_obj.save()
        
        return JsonResponse({
            'success': True,
            'report_id': report_obj.id,
            'title': report_data['title'],
            'file_path': pdf_path,
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def generate_predictions_report(request):
    """Generate a report of recent predictions."""
    try:
        predictions = Prediction.objects.all().values(
            'id', 'student_name', 'predicted_score', 'created_at', 'recommendations'
        )[:100]
        
        if not predictions:
            return JsonResponse({'error': 'No predictions available'}, status=400)
        
        generator = ReportGenerator()
        report_data = generator.generate_prediction_report(list(predictions))
        report_data['title'] = 'Prediction Summary Report'
        
        # Save to database
        report_obj = Report.objects.create(
            title=report_data['title'],
            report_type='predictions',
            content=report_data,
        )
        
        # Create PDF
        pdf_path = generator.create_pdf(report_data, f"predictions_report_{report_obj.id}")
        report_obj.file_path = pdf_path
        report_obj.save()
        
        return JsonResponse({
            'success': True,
            'report_id': report_obj.id,
            'title': report_data['title'],
            'file_path': pdf_path,
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def generate_model_comparison_report(request):
    """Generate a model comparison report."""
    try:
        models = MLModel.objects.all().values(
            'id', 'name', 'model_type', 'r2_score', 'rmse', 'mae', 'is_active'
        )
        
        if not models:
            return JsonResponse({'error': 'No models available'}, status=400)
        
        generator = ReportGenerator()
        report_data = generator.generate_model_comparison_report(list(models))
        report_data['title'] = 'Model Comparison Report'
        
        # Save to database
        report_obj = Report.objects.create(
            title=report_data['title'],
            report_type='model_comparison',
            content=report_data,
        )
        
        # Create PDF
        pdf_path = generator.create_pdf(report_data, f"model_comparison_{report_obj.id}")
        report_obj.file_path = pdf_path
        report_obj.save()
        
        return JsonResponse({
            'success': True,
            'report_id': report_obj.id,
            'title': report_data['title'],
            'file_path': pdf_path,
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def export_data(request):
    """Export dataset in CSV or JSON format."""
    try:
        export_format = request.GET.get('format', 'csv')  # csv or json
        
        records = StudentRecord.objects.all().values()
        if not records:
            return JsonResponse({'error': 'No data available'}, status=400)
        
        df = pd.DataFrame(list(records))
        generator = ReportGenerator()
        
        filename = f"innovation_dataset_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
        
        if export_format == 'json':
            file_path = generator.export_json(df.to_dict(orient='records'), filename)
        else:  # csv
            file_path = generator.export_csv(df, filename)
        
        # Log communication
        CommunicationLog.objects.create(
            comm_type='export',
            recipient='System',
            subject=f'Data Export - {export_format.upper()}',
            content=f'Exported {len(df)} records',
            status='sent',
        )
        
        return JsonResponse({
            'success': True,
            'file_path': file_path,
            'format': export_format,
            'records_count': len(df),
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def list_reports(request):
    """Get list of all generated reports."""
    reports = Report.objects.all().values(
        'id', 'title', 'report_type', 'created_at', 'file_path'
    )[:50]
    return JsonResponse({
        'reports': list(reports)
    })


def download_report(request, report_id):
    """Download a generated report."""
    try:
        report = Report.objects.get(id=report_id)
        if report.file_path and Path(report.file_path).exists():
            return FileResponse(
                open(report.file_path, 'rb'),
                as_attachment=True,
                filename=f"{report.title}.pdf"
            )
        return JsonResponse({'error': 'Report file not found'}, status=404)
    except Report.DoesNotExist:
        return JsonResponse({'error': 'Report not found'}, status=404)


def get_communication_logs(request):
    """Get communication logs."""
    logs = CommunicationLog.objects.all().values(
        'id', 'comm_type', 'recipient', 'subject', 'status', 'created_at'
    )[:100]
    return JsonResponse({
        'logs': list(logs)
    })


def admin_dashboard(request):
    """Admin dashboard with system overview and management."""
    try:
        # Get system stats
        total_students = StudentRecord.objects.count()
        total_models = MLModel.objects.count()
        total_predictions = Prediction.objects.count()
        total_reports = Report.objects.count()
        
        # Get active model
        active_model = MLModel.objects.filter(is_active=True).first()
        
        # Get recent logs
        recent_logs = SystemLog.objects.all()[:10]
        
        # Get system configuration
        config = SystemConfiguration.objects.first() or SystemConfiguration.objects.create()
        
        # Calculate statistics
        models_by_type = MLModel.objects.values('model_type').count()
        predictions_this_week = Prediction.objects.filter(
            created_at__gte=pd.Timestamp.now() - pd.Timedelta(days=7)
        ).count() if pd.Timestamp else 0
        
        context = {
            'total_students': total_students,
            'total_models': total_models,
            'total_predictions': total_predictions,
            'total_reports': total_reports,
            'active_model': active_model,
            'recent_logs': recent_logs,
            'config': config,
            'models_by_type': models_by_type,
            'predictions_this_week': predictions_this_week,
        }
        
        return render(request, 'analysis/admin-dashboard.html', context)
    
    except Exception as e:
        return render(request, 'analysis/admin-dashboard.html', {
            'error': f'Error loading admin dashboard: {str(e)}'
        })


def admin_settings(request):
    """Admin settings configuration page."""
    try:
        config = SystemConfiguration.objects.first() or SystemConfiguration.objects.create()
        
        if request.method == 'POST':
            data = json.loads(request.body)
            
            # Update configuration
            config.platform_name = data.get('platform_name', config.platform_name)
            config.enable_predictions = data.get('enable_predictions', config.enable_predictions)
            config.enable_reports = data.get('enable_reports', config.enable_reports)
            config.enable_exports = data.get('enable_exports', config.enable_exports)
            config.enable_model_training = data.get('enable_model_training', config.enable_model_training)
            config.max_upload_size_mb = int(data.get('max_upload_size_mb', config.max_upload_size_mb))
            config.retention_days = int(data.get('retention_days', config.retention_days))
            config.min_confidence_threshold = float(data.get('min_confidence_threshold', config.min_confidence_threshold))
            config.enable_confidence_intervals = data.get('enable_confidence_intervals', config.enable_confidence_intervals)
            config.cache_enabled = data.get('cache_enabled', config.cache_enabled)
            config.cache_timeout_seconds = int(data.get('cache_timeout_seconds', config.cache_timeout_seconds))
            config.enable_notifications = data.get('enable_notifications', config.enable_notifications)
            config.email_alerts_enabled = data.get('email_alerts_enabled', config.email_alerts_enabled)
            config.save()
            
            # Log the change
            SystemLog.objects.create(
                level='info',
                component='admin',
                message='System configuration updated',
                metadata={'updated_fields': list(data.keys())}
            )
            
            return JsonResponse({'success': True, 'message': 'Settings updated'})
        
        else:
            return render(request, 'analysis/admin-settings.html', {'config': config})
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def admin_system_logs(request):
    """View system logs and events."""
    try:
        logs = SystemLog.objects.all().order_by('-created_at')[:200]
        
        # Filter by level if specified
        level = request.GET.get('level')
        if level:
            logs = logs.filter(level=level)
        
        return render(request, 'analysis/admin-logs.html', {'logs': logs})
    
    except Exception as e:
        return render(request, 'analysis/admin-logs.html', {
            'error': f'Error loading logs: {str(e)}'
        })


def get_system_stats(request):
    """Get system statistics for dashboard."""
    try:
        total_students = StudentRecord.objects.count()
        total_models = MLModel.objects.count()
        total_predictions = Prediction.objects.count()
        total_reports = Report.objects.count()
        
        # Model performance stats
        best_model = MLModel.objects.filter(r2_score__isnull=False).order_by('-r2_score').first()
        
        # Prediction stats
        avg_prediction_score = Prediction.objects.aggregate(
            avg=models.Avg('predicted_score')
        )['avg'] or 0
        
        stats = {
            'total_students': total_students,
            'total_models': total_models,
            'total_predictions': total_predictions,
            'total_reports': total_reports,
            'best_model': {
                'name': best_model.name if best_model else 'N/A',
                'r2_score': float(best_model.r2_score) if best_model and best_model.r2_score else 0,
            } if best_model else None,
            'avg_prediction_score': float(avg_prediction_score),
        }
        
        return JsonResponse(stats)
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def get_system_logs_api(request):
    """Get system logs as JSON."""
    try:
        level = request.GET.get('level')
        limit = int(request.GET.get('limit', 100))
        
        logs_query = SystemLog.objects.all().order_by('-created_at')
        
        if level:
            logs_query = logs_query.filter(level=level)
        
        logs = logs_query[:limit].values(
            'id', 'level', 'component', 'message', 'created_at', 'metadata'
        )
        
        return JsonResponse({
            'logs': list(logs)
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def cleanup_old_data(request):
    """Clean up old data based on retention policy."""
    try:
        config = SystemConfiguration.objects.first()
        if not config:
            return JsonResponse({'error': 'No configuration found'}, status=400)
        
        retention_days = config.retention_days
        cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=retention_days)
        
        # Delete old predictions
        old_predictions = Prediction.objects.filter(created_at__lt=cutoff_date)
        deleted_count = old_predictions.count()
        old_predictions.delete()
        
        # Delete old reports
        old_reports = Report.objects.filter(created_at__lt=cutoff_date)
        old_reports.delete()
        
        # Log the cleanup
        SystemLog.objects.create(
            level='info',
            component='admin',
            message=f'Data cleanup completed. Deleted {deleted_count} old predictions.',
            metadata={'retention_days': retention_days, 'deleted_predictions': deleted_count}
        )
        
        return JsonResponse({
            'success': True,
            'message': f'Cleanup completed. Deleted {deleted_count} records.',
            'deleted_count': deleted_count
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def admin_health_check(request):
    """Check system health status."""
    try:
        health = {
            'database': 'ok',
            'storage': 'ok',
            'models': 'ok',
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        # Check database connectivity
        try:
            StudentRecord.objects.count()
        except Exception as e:
            health['database'] = f'error: {str(e)}'
        
        # Check if models exist
        if MLModel.objects.count() == 0:
            health['models'] = 'warning: no models trained'
        
        # Check active model
        active_model = MLModel.objects.filter(is_active=True).first()
        health['active_model'] = active_model.name if active_model else 'none'
        
        return JsonResponse(health)
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
