import pandas as pd
from django.core.management.base import BaseCommand
from django.conf import settings
from pathlib import Path
from analysis.models import StudentRecord


class Command(BaseCommand):
    help = "Import innovation dataset CSV into StudentRecord model"

    def add_arguments(self, parser):
        parser.add_argument(
            '--file',
            type=str,
            default='innovation_dataset.csv',
            help='CSV file name in project root'
        )

    def handle(self, *args, **options):
        csv_file = options['file']
        csv_path = Path(settings.BASE_DIR) / csv_file
        
        if not csv_path.exists():
            self.stdout.write(
                self.style.ERROR(f'File not found: {csv_path}')
            )
            return
        
        try:
            df = pd.read_csv(csv_path)
            
            # Clear existing records
            StudentRecord.objects.all().delete()
            
            # Create objects from CSV
            objs = [
                StudentRecord(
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
                for _, row in df.iterrows()
            ]
            
            StudentRecord.objects.bulk_create(objs, batch_size=500)
            self.stdout.write(
                self.style.SUCCESS(f'Successfully imported {len(objs)} records')
            )
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'Error importing CSV: {str(e)}')
            )
