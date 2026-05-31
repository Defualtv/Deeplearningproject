# 3DGS Compression

3D Gaussian Splatting (3DGS) represents a major milestone in the field of 3D scene representation [1]. The core idea is to model a scene as a collection of 3D Gaussians, learning their parameters — center, opacity, scale, rotation, and color — to accurately reproduce the input views. Despite its remarkable success, storing the final set of Gaussians requires substantial memory. To address this issue, the authors of [2] proposed organizing the Gaussians on a 2D grid, forming a structure analogous to that of natural images, and then compressing these grids using standard image compression techniques such as JPEG.

The goal of this project is to further enhance this compression scheme by leveraging K-SVD [3], which learns an image-specific dictionary for efficient compression of the Gaussians. Additional 3DGS compression methods and benchmarks are provided in the attached materials.

<https://w-m.github.io/3dgs-compression-survey/>

If interested, contact Rajaei Khatib: <rajaeikhatib@mail.tau.ac.il>.

## References

[1] Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G., 2023. 3D Gaussian splatting for real-time radiance field rendering. *ACM Trans. Graph.*, 42(4), pp.139-1.

[2] Morgenstern, W., Barthel, F., Hilsmann, A. and Eisert, P., 2024, September. Compact 3d scene representation via self-organizing gaussian grids. In *European Conference on Computer Vision* (pp. 18-34). Cham: Springer Nature Switzerland.

[3] M. Aharon, M. Elad and A. Bruckstein, "K-SVD: An algorithm for designing overcomplete dictionaries for sparse representation," in *IEEE Transactions on Signal Processing*, vol. 54, no. 11, pp. 4311-4322, Nov. 2006, doi: 10.1109/TSP.2006.881199.
