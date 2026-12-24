import numpy as np
import cv2
import sklearn.metrics as skm
from scipy.signal import convolve2d
import math
from skimage.metrics import structural_similarity as ssim

def image_read_cv2(path, mode='RGB'):
    img_BGR = cv2.imread(path).astype('float32')
    assert mode == 'RGB' or mode == 'GRAY' or mode == 'YCrCb', 'mode error'
    if mode == 'RGB':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2RGB)
    elif mode == 'GRAY':  
        img = np.round(cv2.cvtColor(img_BGR, cv2.COLOR_BGR2GRAY))
    elif mode == 'YCrCb':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2YCrCb)
    return img

class Evaluator():
    @classmethod
    def input_check(cls, imgF, imgA=None, imgB=None): 
        """检查输入并确保数据在合适范围内"""
        if imgA is None:
            assert isinstance(imgF, np.ndarray), 'type error'
            assert len(imgF.shape) == 2, 'dimension error'
            # 确保数据在 [0, 255] 范围内
            imgF = np.clip(imgF, 0, 255)
            return imgF, None, None
        else:
            assert isinstance(imgF, np.ndarray) and isinstance(imgA, np.ndarray) and isinstance(imgB, np.ndarray), 'type error'
            assert imgF.shape == imgA.shape == imgB.shape, 'shape error'
            assert len(imgF.shape) == 2, 'dimension error'
            # 确保所有数据在 [0, 255] 范围内
            imgF = np.clip(imgF, 0, 255)
            imgA = np.clip(imgA, 0, 255)
            imgB = np.clip(imgB, 0, 255)
            return imgF, imgA, imgB

    @classmethod
    def EN(cls, img):  # entropy
        img, _, _ = cls.input_check(img)
        # 将图像转换为 uint8 并计算熵
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
        hist, _ = np.histogram(img_uint8, bins=256, range=(0, 256))
        hist = hist / hist.sum()
        # 移除零概率
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))

    @classmethod
    def SD(cls, img):
        img, _, _ = cls.input_check(img)
        return np.std(img)

    @classmethod
    def SF(cls, img):
        img, _, _ = cls.input_check(img)
        # 计算行方向和列方向的差分
        rf = np.diff(img, axis=1)  # 行方向
        cf = np.diff(img, axis=0)  # 列方向
        
        # 计算空间频率
        rf_var = np.mean(rf**2)
        cf_var = np.mean(cf**2)
        
        return np.sqrt(rf_var + cf_var)

    @classmethod
    def AG(cls, img):  # Average gradient
        img, _, _ = cls.input_check(img)
        Gx, Gy = np.zeros_like(img), np.zeros_like(img)

        Gx[:, 0] = img[:, 1] - img[:, 0]
        Gx[:, -1] = img[:, -1] - img[:, -2]
        Gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2

        Gy[0, :] = img[1, :] - img[0, :]
        Gy[-1, :] = img[-1, :] - img[-2, :]
        Gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
        return np.mean(np.sqrt((Gx ** 2 + Gy ** 2) / 2))

    @classmethod
    def MI(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        
        def calculate_mi(img1, img2, bins=64):
            """计算两个图像之间的互信息"""
            # 将图像量化为指定数量的 bin
            img1_quant = np.digitize(img1.flatten(), np.linspace(0, 256, bins+1)[:-1])
            img2_quant = np.digitize(img2.flatten(), np.linspace(0, 256, bins+1)[:-1])
            
            # 计算互信息
            return skm.mutual_info_score(img1_quant, img2_quant)
        
        mi_AF = calculate_mi(image_F, image_A)
        mi_BF = calculate_mi(image_F, image_B)
        
        return mi_AF + mi_BF

    @classmethod
    def MSE(cls, image_F, image_A, image_B):  # MSE
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        return (np.mean((image_A - image_F) ** 2) + np.mean((image_B - image_F) ** 2)) / 2

    @classmethod
    def CC(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        
        def correlation_coefficient(x, y):
            """计算相关系数"""
            x_flat = x.flatten()
            y_flat = y.flatten()
            return np.corrcoef(x_flat, y_flat)[0, 1]
        
        rAF = correlation_coefficient(image_A, image_F)
        rBF = correlation_coefficient(image_B, image_F)
        
        return (rAF + rBF) / 2

    @classmethod
    def PSNR(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        mse = cls.MSE(image_F, image_A, image_B)
        if mse == 0:
            return float('inf')
        return 10 * np.log10(255**2 / mse)

    @classmethod
    def SCD(cls, image_F, image_A, image_B):  # The sum of the correlations of differences
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        
        imgF_A = image_F - image_A
        imgF_B = image_F - image_B
        
        def correlation_coefficient(x, y):
            x_flat = x.flatten()
            y_flat = y.flatten()
            return np.corrcoef(x_flat, y_flat)[0, 1]
        
        corr1 = correlation_coefficient(image_A, imgF_B)
        corr2 = correlation_coefficient(image_B, imgF_A)
        
        return corr1 + corr2

    @classmethod
    def VIFF(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        return cls.compare_viff(image_A, image_F) + cls.compare_viff(image_B, image_F)

    @classmethod
    def compare_viff(cls, ref, dist):
        """计算一对图像的VIFF"""
        sigma_nsq = 2
        eps = 1e-10
        
        # 确保输入是浮点类型
        ref = ref.astype(np.float32)
        dist = dist.astype(np.float32)
        
        num = 0.0
        den = 0.0
        
        for scale in range(1, 5):
            N = 2 ** (4 - scale + 1) + 1
            sd = N / 5.0
            
            # 创建高斯核
            m, n = [(ss - 1.) / 2. for ss in (N, N)]
            y, x = np.ogrid[-m:m + 1, -n:n + 1]
            h = np.exp(-(x * x + y * y) / (2. * sd * sd))
            h[h < np.finfo(h.dtype).eps * h.max()] = 0
            sumh = h.sum()
            if sumh != 0:
                win = h / sumh
            
            if scale > 1:
                # 使用对称边界条件
                ref = convolve2d(ref, np.rot90(win, 2), mode='same', boundary='symm')
                dist = convolve2d(dist, np.rot90(win, 2), mode='same', boundary='symm')
                ref = ref[::2, ::2]
                dist = dist[::2, ::2]
            
            # 计算统计量
            mu1 = convolve2d(ref, np.rot90(win, 2), mode='same', boundary='symm')
            mu2 = convolve2d(dist, np.rot90(win, 2), mode='same', boundary='symm')
            
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            
            sigma1_sq = convolve2d(ref * ref, np.rot90(win, 2), mode='same', boundary='symm') - mu1_sq
            sigma2_sq = convolve2d(dist * dist, np.rot90(win, 2), mode='same', boundary='symm') - mu2_sq
            sigma12 = convolve2d(ref * dist, np.rot90(win, 2), mode='same', boundary='symm') - mu1_mu2
            
            # 避免负数
            sigma1_sq = np.maximum(sigma1_sq, 0)
            sigma2_sq = np.maximum(sigma2_sq, 0)
            
            # 计算VIFF分量
            g = np.zeros_like(sigma1_sq)
            mask = sigma1_sq > eps
            g[mask] = sigma12[mask] / (sigma1_sq[mask] + eps)
            
            sv_sq = sigma2_sq - g * sigma12
            sv_sq = np.maximum(sv_sq, eps)
            
            # 累加
            num += np.sum(np.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)))
            den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))
        
        if den == 0:
            return 0.0
        
        vifp = num / den
        
        if np.isnan(vifp):
            return 0.0
        else:
            return min(vifp, 1.0)  # 限制在 [0, 1] 范围内

    @classmethod
    def Qabf(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        
        # 计算梯度幅值和方向
        def compute_gradient(img):
            # 使用 Sobel 算子
            sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
            sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
            
            Gx = convolve2d(img, sobel_x, mode='same', boundary='symm')
            Gy = convolve2d(img, sobel_y, mode='same', boundary='symm')
            
            # 梯度幅值
            g = np.sqrt(Gx**2 + Gy**2)
            
            # 梯度方向
            a = np.zeros_like(g)
            mask = Gx != 0
            a[mask] = np.arctan(Gy[mask] / Gx[mask])
            a[~mask] = np.pi / 2  # 垂直梯度
            
            return g, a
        
        gA, aA = compute_gradient(image_A)
        gB, aB = compute_gradient(image_B)
        gF, aF = compute_gradient(image_F)
        
        # 计算 QAF 和 QBF
        def compute_q(g1, a1, g2, a2):
            # 梯度幅值比较
            G = np.zeros_like(g1)
            mask = g1 > g2
            G[mask] = g2[mask] / (g1[mask] + 1e-10)
            G[~mask] = g1[~mask] / (g2[~mask] + 1e-10)
            
            # 梯度方向比较
            A = 1 - np.abs(a1 - a2) / (np.pi / 2)
            
            # Q 值计算
            Qg = 1.0 / (1.0 + np.exp(-15.0 * (G - 0.5)))
            Qa = 1.0 / (1.0 + np.exp(-22.0 * (A - 0.8)))
            Q = Qg * Qa
            
            return Q
        
        QAF = compute_q(gA, aA, gF, aF)
        QBF = compute_q(gB, aB, gF, aF)
        
        # 计算最终 Qabf
        numerator = np.sum(gA * QAF + gB * QBF)
        denominator = np.sum(gA + gB)
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator

    @classmethod
    def SSIM(cls, image_F, image_A, image_B):
        image_F, image_A, image_B = cls.input_check(image_F, image_A, image_B)
        
        # 计算 SSIM，明确指定数据范围
        ssim_af = ssim(image_F, image_A, data_range=255, win_size=7)
        ssim_bf = ssim(image_F, image_B, data_range=255, win_size=7)
        
        # 返回平均值
        return (ssim_af + ssim_bf) / 2.0


