import json
import pandas as pd
from pathlib import Path
from django.conf import settings
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.units import inch
from io import BytesIO


class ReportGenerator:
    """Generate professional reports in PDF and other formats."""
    
    def __init__(self):
        self.reports_dir = Path(settings.BASE_DIR) / 'reports'
        self.reports_dir.mkdir(exist_ok=True)
    
    def generate_summary_report(self, dataset_stats, model_info=None):
        """Generate a summary report of the dataset and model performance."""
        report_data = {
            'report_type': 'summary',
            'timestamp': datetime.now().isoformat(),
            'dataset': {
                'total_records': dataset_stats.get('total_records', 0),
                'avg_gpa': dataset_stats.get('avg_gpa', 0),
                'avg_innovation_score': dataset_stats.get('avg_innovation_score', 0),
                'avg_growth': dataset_stats.get('avg_growth', 0),
            },
            'model': {}
        }
        
        if model_info:
            report_data['model'] = {
                'name': model_info.get('name', 'N/A'),
                'type': model_info.get('model_type', 'N/A'),
                'r2_score': model_info.get('r2_score', 0),
                'rmse': model_info.get('rmse', 0),
                'mae': model_info.get('mae', 0),
            }
        
        return report_data
    
    def generate_prediction_report(self, predictions_list):
        """Generate a report of recent predictions."""
        report_data = {
            'report_type': 'predictions',
            'timestamp': datetime.now().isoformat(),
            'total_predictions': len(predictions_list),
            'predictions': []
        }
        
        for pred in predictions_list:
            report_data['predictions'].append({
                'student_name': pred.get('student_name', 'Unknown'),
                'predicted_score': pred.get('predicted_score', 0),
                'created_at': pred.get('created_at', ''),
                'recommendations_count': len(pred.get('recommendations', [])),
            })
        
        return report_data
    
    def generate_model_comparison_report(self, models_list):
        """Generate a comparison report of multiple models."""
        report_data = {
            'report_type': 'model_comparison',
            'timestamp': datetime.now().isoformat(),
            'total_models': len(models_list),
            'models': []
        }
        
        for model in models_list:
            report_data['models'].append({
                'name': model.get('name', 'Unknown'),
                'type': model.get('model_type', 'N/A'),
                'r2_score': model.get('r2_score', 0),
                'rmse': model.get('rmse', 0),
                'mae': model.get('mae', 0),
                'is_active': model.get('is_active', False),
            })
        
        # Sort by R2 score
        report_data['models'] = sorted(
            report_data['models'],
            key=lambda x: x['r2_score'],
            reverse=True
        )
        
        return report_data
    
    def generate_detailed_analysis(self, df, model_metrics):
        """Generate a detailed analysis report from dataset."""
        report_data = {
            'report_type': 'detailed',
            'timestamp': datetime.now().isoformat(),
            'dataset_summary': {
                'record_count': len(df),
                'columns': len(df.columns),
                'memory_usage': float(df.memory_usage().sum() / 1024**2),  # MB
            },
            'statistical_summary': {},
            'model_performance': model_metrics
        }
        
        # Add statistics for key columns
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols[:10]:  # Limit to first 10 numeric columns
            report_data['statistical_summary'][col] = {
                'mean': float(df[col].mean()) if df[col].dtype != 'object' else None,
                'std': float(df[col].std()) if df[col].dtype != 'object' else None,
                'min': float(df[col].min()) if df[col].dtype != 'object' else None,
                'max': float(df[col].max()) if df[col].dtype != 'object' else None,
            }
        
        return report_data
    
    def create_pdf(self, report_data, filename):
        """Create a PDF report from report data."""
        pdf_path = self.reports_dir / f"{filename}.pdf"
        
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#0ea5e9'),
            spaceAfter=30,
        )
        story.append(Paragraph(report_data.get('title', 'Report'), title_style))
        story.append(Spacer(1, 0.3*inch))
        
        # Timestamp
        timestamp = report_data.get('timestamp', 'N/A')
        story.append(Paragraph(f"<b>Generated:</b> {timestamp}", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        # Summary section
        if 'dataset' in report_data:
            story.append(Paragraph("Dataset Summary", styles['Heading2']))
            data = [
                ['Metric', 'Value'],
                ['Total Records', str(report_data['dataset'].get('total_records', 0))],
                ['Avg GPA', f"{report_data['dataset'].get('avg_gpa', 0):.2f}"],
                ['Avg Innovation Score', f"{report_data['dataset'].get('avg_innovation_score', 0):.2f}"],
                ['Avg Growth', f"{report_data['dataset'].get('avg_growth', 0):.2f}"],
            ]
            table = Table(data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0ea5e9')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 14),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)
            story.append(Spacer(1, 0.3*inch))
        
        # Model section
        if 'model' in report_data and report_data['model']:
            story.append(PageBreak())
            story.append(Paragraph("Model Performance", styles['Heading2']))
            data = [
                ['Metric', 'Value'],
                ['Model Name', report_data['model'].get('name', 'N/A')],
                ['Model Type', report_data['model'].get('type', 'N/A')],
                ['R² Score', f"{report_data['model'].get('r2_score', 0):.4f}"],
                ['RMSE', f"{report_data['model'].get('rmse', 0):.4f}"],
                ['MAE', f"{report_data['model'].get('mae', 0):.4f}"],
            ]
            table = Table(data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#06b6d4')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 14),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)
        
        # Build PDF
        doc.build(story)
        return str(pdf_path)
    
    def export_csv(self, data, filename):
        """Export data to CSV format."""
        csv_path = self.reports_dir / f"{filename}.csv"
        
        if isinstance(data, list) and len(data) > 0:
            df = pd.DataFrame(data)
            df.to_csv(csv_path, index=False)
        elif isinstance(data, pd.DataFrame):
            data.to_csv(csv_path, index=False)
        
        return str(csv_path)
    
    def export_json(self, data, filename):
        """Export data to JSON format."""
        json_path = self.reports_dir / f"{filename}.json"
        
        with open(json_path, 'w') as f:
            if isinstance(data, pd.DataFrame):
                json.dump(data.to_dict(orient='records'), f, indent=2, default=str)
            else:
                json.dump(data, f, indent=2, default=str)
        
        return str(json_path)
