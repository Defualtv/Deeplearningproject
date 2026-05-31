# Efficient Compression of 3D Gaussian Splatting Representations Using Learned Sparse Dictionaries

**Course:** 0510725501 - Deep Learning  
**Document:** Project Proposal  
**Students:** Gabriel badarny, Ahmad Khalifa  
**Date:** 22/01/2026

## Motivation

3D Gaussian Splatting (3DGS) enables high-quality real-time rendering of 3D scenes but suffers from a large memory footprint due to the need to store a high number of Gaussian parameters. Previous work proposed organizing these parameters into 2D grid structures and compressing them using standard image compression methods such as JPEG. While effective, such approaches do not fully exploit the redundancy present in the Gaussian grids.

This project aims to slightly extend the existing grid-based compression framework by applying K-SVD dictionary learning to achieve improved compression efficiency while maintaining acceptable rendering quality.

## Objectives

The main objectives of this project are:

- Apply K-SVD-based sparse coding to 3DGS parameter grids.
- Compare compression performance against a JPEG baseline.
- Analyze the trade-off between compression ratio and rendering quality.

## Methodology

### Baseline Representation

We begin with pretrained 3D Gaussian Splatting scenes. The Gaussian parameters will be organized into 2D grid structures, following prior work that maps Gaussians to image-like representations.

### Compression Pipeline

Compression will be performed using:

- JPEG as a baseline.
- K-SVD dictionary learning for sparse representation.

The compressed data will be reconstructed and rendered using the standard 3DGS pipeline.

### Reconstruction and Rendering

Compressed representations will be decoded back into Gaussian parameters, and scenes will be rendered using the standard 3DGS rendering pipeline.

## Evaluation

Performance will be evaluated using:

- Compression ratio.
- PSNR / SSIM of rendered images.
- Visual comparison of reconstructed scenes.

## Scope and Feasibility

The project avoids training new 3D models and focuses on post-processing compression, making it feasible within the course timeframe. The implementation relies on well-established methods and existing 3DGS outputs.

## Conclusion

This project explores a lightweight extension to existing 3DGS compression techniques by incorporating sparse dictionary learning. The goal is to evaluate whether classical sparse representations can provide practical benefits for modern 3D scene representations.
