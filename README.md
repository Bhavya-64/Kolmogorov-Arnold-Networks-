Kolmogorov-Arnold Networks for Inverse Design of Aspheric Lenses
Project Overview

This project explores the use of Kolmogorov-Arnold Networks (KANs), a new machine learning architecture, to design aspheric lenses with desired optical properties. Instead of manually testing many lens shapes, the model learns from data and predicts the lens parameters required to achieve a specific focal length while minimizing spherical aberration. 

IDEA ND PROCEDURE

The goal is to demonstrate how modern machine learning can simplify optical design problems that traditionally require complex simulations.

Motivation

Designing high-quality lenses normally requires:

Trial-and-error simulations

Expensive optical software

Deep expertise in optics

This project applies machine learning to automatically discover optimal lens parameters, making the process faster and more accessible. 

IDEA ND PROCEDURE

Key Idea: Inverse Design

Traditional workflow:

Lens Shape → Optical Performance

This project reverses the process:

Desired Performance → Lens Shape

Example goal:

Focal length = 50 mm

Minimal spherical aberration

The model predicts the lens parameters needed to achieve that goal. 

IDEA ND PROCEDURE

Why Kolmogorov-Arnold Networks (KAN)?

KANs are a recent machine learning model introduced in 2024.

Advantages:

More interpretable than traditional neural networks

Can produce understandable mathematical relationships

Potentially useful for scientific and engineering problems

Most previous optical design research uses standard neural networks. This project explores a new direction using KANs. 

IDEA ND PROCEDURE

Project Workflow
1. Generate Lens Dataset

Random lens parameters are created such as:

Radius of curvature

Thickness

Refractive index

Conic constant

For each lens, the system calculates:

Focal length

Spherical aberration

This dataset is used to train the model. 

IDEA ND PROCEDURE

2. Train the KAN Model

The model learns the relationship between:

Lens Parameters → Optical Performance

After training, it can predict focal length and aberration for new lens designs.

3. Inverse Design

The trained model is used to search for lens parameters that satisfy specific targets.

Example:

Target

Focal Length: 50 mm

Low Spherical Aberration

Output

Radius

Thickness

Conic constant

Refractive index

4. Evaluate Results

The results are evaluated using:

Prediction accuracy

Scatter plots comparing predicted vs actual values

Optimization results for target lenses

Technologies Used

Python

PyTorch

NumPy

Matplotlib

Machine Learning

Optical Design Concepts

Expected Output

The system produces:

Optimized lens parameters

Prediction graphs

Model training metrics

Example output:

Optimized Lens Parameters
Radius: 25.3 mm
Thickness: 3.1 mm
Refractive Index: 1.5
Applications

Camera lens design

Optical systems

Imaging devices

Scientific instrumentation

Computational optics research
