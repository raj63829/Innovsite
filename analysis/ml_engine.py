import json
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from pathlib import Path
from django.conf import settings


class MLTrainer:
    """Machine learning model trainer and manager."""
    
    MODEL_REGISTRY = {
        'rf': RandomForestRegressor,
        'svm': SVR,
        'nn': MLPRegressor,
        'gb': GradientBoostingRegressor,
        'lr': LinearRegression,
    }
    
    DEFAULT_HYPERPARAMS = {
        'rf': {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'random_state': 42,
        },
        'svm': {
            'kernel': 'rbf',
            'C': 100,
            'gamma': 'scale',
        },
        'nn': {
            'hidden_layer_sizes': (64, 32),
            'max_iter': 1000,
            'random_state': 42,
            'learning_rate_init': 0.001,
        },
        'gb': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5,
            'random_state': 42,
        },
        'lr': {
            'fit_intercept': True,
        },
    }
    
    def __init__(self):
        self.models_dir = Path(settings.BASE_DIR) / 'trained_models'
        self.models_dir.mkdir(exist_ok=True)
    
    def get_default_hyperparams(self, model_type):
        """Get default hyperparameters for a model type."""
        return self.DEFAULT_HYPERPARAMS.get(model_type, {})
    
    def train_model(self, df, model_type, selected_features, target='final_innovation_score', 
                   hyperparameters=None, test_size=0.2):
        """
        Train a machine learning model.
        
        Args:
            df: DataFrame with data
            model_type: Type of model ('rf', 'svm', 'nn', 'gb', 'lr')
            selected_features: List of features to use
            target: Target column name
            hyperparameters: Custom hyperparameters (dict)
            test_size: Test set size ratio
        
        Returns:
            Dictionary with model, metrics, and metadata
        """
        try:
            # Prepare data
            X = df[selected_features]
            y = df[target]
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Get hyperparameters
            params = hyperparameters or self.get_default_hyperparams(model_type)
            
            # Create and train model
            model_class = self.MODEL_REGISTRY.get(model_type)
            if not model_class:
                raise ValueError(f"Unknown model type: {model_type}")
            
            model = model_class(**params)
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            
            metrics = {
                'r2': float(r2_score(y_test, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
                'mae': float(mean_absolute_error(y_test, y_pred)),
            }
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            metrics['cv_mean'] = float(cv_scores.mean())
            metrics['cv_std'] = float(cv_scores.std())
            
            # Feature importance (if available)
            feature_importance = None
            if hasattr(model, 'feature_importances_'):
                feature_importance = {
                    feat: float(imp)
                    for feat, imp in zip(selected_features, model.feature_importances_)
                }
            
            return {
                'model': model,
                'metrics': metrics,
                'feature_importance': feature_importance,
                'hyperparameters': params,
                'selected_features': selected_features,
                'X_test': X_test,
                'y_test': y_test,
                'y_pred': y_pred,
            }
        
        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")
    
    def save_model(self, model_obj, model_name, model_type):
        """Save trained model to disk."""
        model_path = self.models_dir / f"{model_name}_{model_type}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model_obj, f)
        return str(model_path)
    
    def load_model(self, model_name, model_type):
        """Load trained model from disk."""
        model_path = self.models_dir / f"{model_name}_{model_type}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    
    def compare_models(self, results_list):
        """Compare multiple model results and return ranking."""
        comparison = []
        for result in results_list:
            comparison.append({
                'model_type': result.get('model_type'),
                'name': result.get('name'),
                'r2': result['metrics']['r2'],
                'rmse': result['metrics']['rmse'],
                'mae': result['metrics']['mae'],
                'cv_mean': result['metrics']['cv_mean'],
            })
        
        # Sort by R2 score
        return sorted(comparison, key=lambda x: x['r2'], reverse=True)


class PredictionEngine:
    """Engine for making predictions and generating recommendations."""
    
    def __init__(self, model_obj, trainer=None):
        """
        Initialize prediction engine with a trained model.
        
        Args:
            model_obj: MLModel database object
            trainer: MLTrainer instance (optional)
        """
        self.model_obj = model_obj
        self.trainer = trainer or MLTrainer()
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load trained model from disk."""
        try:
            self.model = self.trainer.load_model(
                self.model_obj.name,
                self.model_obj.model_type
            )
        except Exception as e:
            raise Exception(f"Could not load model: {str(e)}")
    
    def predict(self, input_data):
        """
        Make a single prediction.
        
        Args:
            input_data: Dictionary with feature values
        
        Returns:
            Prediction result with score and confidence
        """
        try:
            # Prepare features in correct order
            features = self.model_obj.selected_features
            X = np.array([[input_data.get(f, 0) for f in features]])
            
            prediction = self.model.predict(X)[0]
            
            result = {
                'predicted_score': float(prediction),
                'model_name': self.model_obj.name,
                'model_type': self.model_obj.model_type,
                'features_used': features,
            }
            
            # Add confidence interval if available
            if hasattr(self.model, 'predict_proba'):
                # For classifiers - not applicable here
                pass
            elif self.model_obj.model_type == 'rf':
                # Get predictions from individual trees for uncertainty
                predictions = np.array([tree.predict(X)[0] for tree in self.model.estimators_])
                std = float(np.std(predictions))
                result['confidence_interval'] = {
                    'lower': float(prediction - 1.96 * std),
                    'upper': float(prediction + 1.96 * std),
                    'std': std,
                }
            
            return result
        
        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")
    
    def generate_recommendations(self, input_data, prediction_score, db_records=None):
        """
        Generate actionable recommendations based on prediction and input data.
        
        Args:
            input_data: Dictionary with feature values
            prediction_score: Predicted innovation score
            db_records: DataFrame with historical data for context
        
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Feature thresholds based on typical ranges
        thresholds = {
            'gpa': 3.5,
            'active_learning_freq_per_week': 3,
            'engagement_index': 0.7,
            'student_participation_score': 0.75,
            'attendance_rate': 0.9,
            'teacher_experience_years': 10,
        }
        
        # Check GPA
        if input_data.get('gpa', 0) < 3.0:
            recommendations.append({
                'category': 'Academic Performance',
                'message': 'Student GPA is below 3.0. Consider academic support and tutoring.',
                'priority': 'high',
                'impact': 'Academic foundation strengthening can improve innovation capacity'
            })
        
        # Check active learning frequency
        if input_data.get('active_learning_freq_per_week', 0) < 2:
            recommendations.append({
                'category': 'Learning Engagement',
                'message': 'Increase active learning activities to at least 2 times per week.',
                'priority': 'high',
                'impact': 'More interactive learning directly correlates with innovation scores'
            })
        
        # Check engagement
        if input_data.get('engagement_index', 0) < 0.6:
            recommendations.append({
                'category': 'Student Engagement',
                'message': 'Engagement index is low. Encourage participation in group projects and discussions.',
                'priority': 'high',
                'impact': 'Higher engagement leads to better innovation outcomes'
            })
        
        # Check participation
        if input_data.get('student_participation_score', 0) < 0.65:
            recommendations.append({
                'category': 'Classroom Participation',
                'message': 'Student participation score is below average. Create more opportunities for contribution.',
                'priority': 'medium',
                'impact': 'Active participation boosts innovation thinking'
            })
        
        # Check attendance
        if input_data.get('attendance_rate', 0) < 0.85:
            recommendations.append({
                'category': 'Attendance',
                'message': 'Attendance rate below 85%. Regular class attendance is crucial.',
                'priority': 'medium',
                'impact': 'Consistent attendance helps build innovation skills'
            })
        
        # Check if project-based learning is enabled
        if not input_data.get('project_based_learning', False):
            recommendations.append({
                'category': 'Teaching Methods',
                'message': 'Enable project-based learning for this student/class.',
                'priority': 'medium',
                'impact': 'Project-based learning significantly enhances innovation capability'
            })
        
        # Check if group work is enabled
        if not input_data.get('group_work', False):
            recommendations.append({
                'category': 'Collaboration',
                'message': 'Incorporate group work into the curriculum.',
                'priority': 'medium',
                'impact': 'Collaborative learning fosters creative thinking'
            })
        
        # Check teacher experience
        if input_data.get('teacher_experience_years', 0) < 5:
            recommendations.append({
                'category': 'Teaching Quality',
                'message': 'Teacher has limited experience. Consider mentoring and professional development.',
                'priority': 'medium',
                'impact': 'Experienced educators implement better innovation strategies'
            })
        
        # Prediction-based recommendations
        if prediction_score < 50:
            recommendations.append({
                'category': 'Overall Strategy',
                'message': 'Predicted innovation score is low. Implement comprehensive intervention strategy.',
                'priority': 'high',
                'impact': 'Multiple coordinated interventions needed for improvement'
            })
        elif prediction_score > 80:
            recommendations.append({
                'category': 'Overall Strategy',
                'message': 'Excellent predicted score! Maintain current approach and consider advanced challenges.',
                'priority': 'low',
                'impact': 'Student is on track for strong innovation outcomes'
            })
        
        return sorted(recommendations, key=lambda x: {'high': 0, 'medium': 1, 'low': 2}[x['priority']])
    
    def batch_predict(self, input_list):
        """
        Make predictions for multiple students.
        
        Args:
            input_list: List of dictionaries with feature values
        
        Returns:
            List of predictions
        """
        results = []
        for input_data in input_list:
            try:
                result = self.predict(input_data)
                results.append(result)
            except Exception as e:
                results.append({'error': str(e)})
        return results

