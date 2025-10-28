from sqlalchemy import Column, Integer, String, Float, JSON, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()

# Model Registry Table
class ModelRegistry(Base):
    __tablename__ = "Model_Registry"
    model_id = Column(Integer, primary_key=True, autoincrement=True)
    user_model_name=Column(String,unique=True,nullable=True)
    model_type = Column(String, nullable=False)
    selected_features = Column(String, nullable=False)
    split = Column(Float, nullable=False)
    evaluation_metrics = Column(JSON, nullable=False)
    model_path = Column(String, nullable=False) 
    timestamp = Column(DateTime, default=datetime.utcnow)

    inferences = relationship("InferenceData", back_populates="model")


# Inference Table
class InferenceData(Base):
    __tablename__ = "Inference_Data"
    id = Column(Integer, primary_key=True, autoincrement=True)  
    inference_id = Column(Integer, nullable=False) 
    model_id = Column(Integer, ForeignKey("Model_Registry.model_id"), nullable=False)
    actual_value = Column(Float, nullable=False)
    predicted_value = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

    model = relationship("ModelRegistry", back_populates="inferences")
    

