# multi-crop-disease-detection
Detection of Health Conditions and Diseases of Multi-Crops Using Deep Learning and Machine Learning Models
Live Deployment - https://harshith-plant-cnn.vercel.app

## Model Optimization and Size Reduction

The trained convolutional neural network was initially saved in the Keras **`.h5`** format; however, the resulting model size exceeded the memory constraints of lightweight cloud deployment environments. To address this limitation, the model was converted to the **TensorFlow Lite (`.tflite`)** format using the TensorFlow Lite Converter. This conversion significantly reduced the model’s storage footprint and runtime memory consumption while retaining the original network architecture and inference behavior. The optimized model enabled stable inference execution within restricted memory limits without requiring retraining.

## Model Storage and Deployment Preparation

Due to repository file size limitations, the optimized TensorFlow Lite model was not stored directly in version control. Instead, the model file was uploaded to cloud-based storage and made publicly accessible via a shareable link. A dedicated download script was created to programmatically retrieve the model during the backend build phase. This approach ensured reproducible deployments while maintaining a lightweight and clean source repository containing only essential configuration and source files.

## Backend Integration and Inference Pipeline

A **Flask-based backend service** was implemented to load the TensorFlow Lite model using the **TFLite Interpreter** and perform image inference at runtime. Supporting files were created to manage class index mappings and dependency installation. The inference pipeline includes image preprocessing, tensor allocation, and prediction generation, with results returned through a RESTful API endpoint. This modular design enables efficient model loading, minimizes memory overhead, and supports reliable inference execution in a cloud-hosted environment.
