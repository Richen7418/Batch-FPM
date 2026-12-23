"""Single-LED Batch-FPM layers and parallel update loop from the research code."""

import random
from math import pi

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import Parameter, functional as F

class ZernikeSurface:

    def generateZernikeSurface10(self, Z, x, y, p):
        surface = Z[0] + Z[1] * x + Z[2] * y + Z[3] * (2 * p(x, 2) + 2 * p(y, 2) - 1) + Z[4] * (p(x, 2) - p(y, 2)) + Z[5] * (2 * x * y) + Z[6] * (3 * p(x, 3) + 3 * x * p(y, 2) - 2 * x) + Z[7] * (3 * p(x, 2) * y + 3 * p(y, 3) - 2 * y) + Z[8] * (3 * p(x, 2) * y - p(y, 3)) + Z[9] * (p(x, 3) - 3 * x * p(y, 2))
        return surface


class Object:

    def __init__(self, config):
        super(Object, self).__init__()
        self.config = config
        M = self.config.object_size
        self.complex_distribution = np.zeros([M, M])
        self.fourier_distribution = np.zeros([M, M])

    def createObject(self, amp, phase):
        M = self.config.object_size
        amp = cv2.resize(amp, (M, M), interpolation=cv2.INTER_CUBIC)
        phase = cv2.resize(phase, (M, M), interpolation=cv2.INTER_CUBIC)
        phase = cv2.normalize(phase, None, -1.0, 1.0, cv2.NORM_MINMAX)
        self.complex_distribution = amp * np.exp(1j * 0.5 * pi * phase)
        self.fourier_distribution = np.fft.fftshift(np.fft.fft2(self.complex_distribution))


class LedArrayV4:

    def __init__(self, config):
        super(LedArrayV4, self).__init__()
        self.config = config
        N = self.config.arraysize
        self.loc = []
        self.kxky = []
        self.delta_kxky = []
        self.delta_xytheta = []
        self.numxy_center = []
        self.pattern_led_num = 4

    def createLedLocation(self):
        N = self.config.arraysize
        gap = self.config.led_gap
        delta_x = self.config.x_offset
        delta_y = self.config.y_offset
        theta = self.config.theta_offset
        xlocation = np.zeros([N ** 2])
        ylocation = np.zeros([N ** 2])
        for i in range(1, N + 1):
            xlocation[N * (i - 1):N + N * (i - 1)] = np.arange(-(N - 1) / 2, N / 2, 1) * gap
            ylocation[N * (i - 1):N + N * (i - 1)] = ((N - 1) / 2 - (i - 1)) * gap
        x_location = xlocation * np.cos(theta) - ylocation * np.sin(theta) + delta_x
        y_location = xlocation * np.sin(theta) + ylocation * np.cos(theta) + delta_y
        return (x_location, y_location)

    def generateIlluminationSequence(self):
        N = self.config.arraysize
        n = (N + 1) / 2
        sequence = np.zeros([2, N ** 2])
        sequence[0, 0] = n
        sequence[1, 0] = n
        dx = 1
        dy = -1
        stepx = 1
        stepy = -1
        direction = 1
        counter = 0
        i = 1
        while i < N ** 2:
            counter += 1
            if direction == 1:
                sequence[0, i] = sequence[0, i - 1] + dx
                sequence[1, i] = sequence[1, i - 1]
                if counter == abs(stepx):
                    counter = 0
                    direction = direction * -1
                    dx = dx * -1
                    stepx = stepx * -1
                    if stepx > 0:
                        stepx += 1
                    else:
                        stepx -= 1
            else:
                sequence[0, i] = sequence[0, i - 1]
                sequence[1, i] = sequence[1, i - 1] + dy
                if counter == abs(stepy):
                    counter = 0
                    direction = direction * -1
                    dy = dy * -1
                    stepy = stepy * -1
                    if stepy > 0:
                        stepy += 1
                    else:
                        stepy -= 1
            i += 1
        illumination_sequence = (sequence[0, :] - 1) * N + sequence[1, :]
        return illumination_sequence

    def createIlluminationAngle(self):
        h = self.config.led_height
        k0 = self.config.k0
        dkxy = self.config.dkxy
        M = self.config.object_size
        x, y = self.createLedLocation()
        seq = self.generateIlluminationSequence()
        kx_relative = -np.sin(np.arctan(x / h))
        ky_relative = -np.sin(np.arctan(y / h))
        kx = -k0 * kx_relative
        ky = k0 * ky_relative
        kx_center = np.round((M + 1) / 2 + kx / dkxy) - 1
        ky_center = np.round((M + 1) / 2 + ky / dkxy) - 1
        test = np.zeros([self.config.arraysize ** 2, 2])
        for i, value in enumerate(seq):
            value = int(value) - 1
            self.loc.append([x[value], y[value]])
            self.kxky.append([kx[value], ky[value]])
            self.numxy_center.append([kx_center[value], ky_center[value]])
            test[i, 0] = kx[value]
            test[i, 1] = ky[value]


class MultiplyLayer(nn.Module):

    def __init__(self, config):
        super(MultiplyLayer, self).__init__()
        self.config = config


class AngularSpecteumDiffractionLayer(MultiplyLayer):

    def __init__(self, config):
        super(AngularSpecteumDiffractionLayer, self).__init__(config)
        m = self.config.capture_size
        psize = self.config.HR_pixel_size
        t_k0 = torch.ones([m, m]) * self.config.k0
        kxy = torch.linspace(-pi / psize, pi / psize, m)
        [kx_map, ky_map] = torch.meshgrid(kxy, kxy, indexing='ij')
        self.kz_map = Parameter(torch.sqrt(torch.square(t_k0) - torch.square(kx_map) - torch.square(ky_map)), requires_grad=False)
        self.mask = Parameter(torch.square(t_k0) - torch.square(kx_map) - torch.square(ky_map) > 0, requires_grad=False)
        self.weight = Parameter(torch.Tensor(1), requires_grad=self.config.en_optim_defocus)

    def forward(self, input_real, input_imag):
        kzm = self.kz_map
        mask = self.mask
        de = self.weight
        output_real = input_real * (torch.cos(kzm * de) * mask) - input_imag * (torch.sin(kzm * de) * mask)
        output_imag = input_real * (torch.sin(kzm * de) * mask) + input_imag * (torch.cos(kzm * de) * mask)
        return (output_real, output_imag)


class CropForwardPupilLayerV4(MultiplyLayer):

    def __init__(self, config):
        super(CropForwardPupilLayerV4, self).__init__(config)
        M = self.config.capture_size
        m = self.config.CTFsize
        pad = (M - m) // 2
        if pad * 2 == M - m:
            pad_ = pad
        else:
            pad_ = pad + 1
        self.pad = pad
        self.pad_ = pad_
        fxy = torch.linspace(-1, 1, m)
        fx_map, fy_map = torch.meshgrid(fxy, fxy, indexing='ij')
        window = torch.ones([m, m])
        circular_mask = torch.square(fx_map) + torch.square(fy_map) >= 1
        window[circular_mask] = 0
        self.fx_map = fx_map.to(self.config.device)
        self.fy_map = fy_map.to(self.config.device)
        self.window = Parameter(F.pad(window, (pad, pad_, pad, pad_)), requires_grad=False)


class CropForwardZernikePupilLayerV4(CropForwardPupilLayerV4, ZernikeSurface):

    def __init__(self, config):
        super(CropForwardZernikePupilLayerV4, self).__init__(config)
        self.weights = Parameter(torch.Tensor(10), requires_grad=self.config.en_optim_pupil)
        self.weights = Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), requires_grad=self.config.en_optim_pupil)

    def __norm(self, x):
        PI = torch.tensor(pi)
        max = torch.max(x)
        min = torch.min(x)
        if max - min != 0:
            y = (x - min) / (max - min) * PI / 2
        else:
            y = x / max * PI / 2
        return y

    def forward(self, E_in):
        zer = self.weights
        pad = self.pad
        pad_ = self.pad_
        zernike_pupil = self.generateZernikeSurface10(zer, self.fx_map, self.fy_map, p=lambda x, n: torch.pow(x, n))
        zernike_pupil = F.pad(zernike_pupil, (pad, pad_, pad, pad_)) * self.window
        zernike_pupil = self.__norm(zernike_pupil)
        pupil_real = torch.cos(zernike_pupil)
        pupil_imag = torch.sin(zernike_pupil)
        E_out = (pupil_real + 1j * pupil_imag) * E_in * self.window
        return E_out


class CropLayerV4(MultiplyLayer):

    def __init__(self, config):
        super(CropLayerV4, self).__init__(config)

    def parallel_crop(self, init_sourece, obj):
        crop_objs = []
        m = self.config.capture_size
        for i in range(len(init_sourece)):
            input = init_sourece[i]
            kxl = torch.round(input[0] - m / 2).int()
            kyl = torch.round(input[1] - m / 2).int()
            kxh = torch.round(input[0] + m / 2).int()
            kyh = torch.round(input[1] + m / 2).int()
            crop_objs.append(obj[kxl:kxh, kyl:kyh])
        return torch.stack(crop_objs, dim=0)

    def forward(self, input, obj):
        m = self.config.capture_size
        kxl = torch.round(input[0] - m / 2).int()
        kyl = torch.round(input[1] - m / 2).int()
        kxh = torch.round(input[0] + m / 2).int()
        kyh = torch.round(input[1] + m / 2).int()
        output = obj[kxl:kxh, kyl:kyh]
        return output


class CropForwardObjectLayerV4(MultiplyLayer):

    def __init__(self, config):
        super(CropForwardObjectLayerV4, self).__init__(config)
        M = self.config.object_size
        self.weights = Parameter(torch.Tensor(M, M), requires_grad=self.config.en_optim_object)

    def forward(self):
        output = self.weights
        return output


class FPMN(MultiplyLayer):

    def __init__(self, config):
        super(FPMN, self).__init__(config)
        self.config = config
        self.Or = CropForwardObjectLayerV4(config)
        self.Oi = CropForwardObjectLayerV4(config)
        self.Crop = CropLayerV4(config)
        self.Pupil = CropForwardZernikePupilLayerV4(config)
        self.Defocus = AngularSpecteumDiffractionLayer(config)

    def forward(self, input, idx):
        O_r = self.Or()
        O_i = self.Oi()
        E = O_r + 1j * O_i
        E = self.Crop(input, E)
        E = self.Pupil(E)
        E_r = E.real
        E_i = E.imag
        E_r, E_i = self.Defocus(E_r, E_i)
        E = E_r + 1j * E_i
        E = torch.fft.ifft2(E)
        intensity = torch.abs(E)
        return intensity / 16

    def parallel_forward(self, init_source):
        O_r = self.Or()
        O_i = self.Oi()
        E = O_r + 1j * O_i
        E = self.Crop.parallel_crop(init_source, E)
        E = self.Pupil(E)
        E_r = E.real
        E_i = E.imag
        E_r, E_i = self.Defocus(E_r, E_i)
        E = E_r + 1j * E_i
        E = E.permute(1, 2, 0)
        E = torch.fft.ifft2(E, dim=(0, 1))
        intensity = torch.abs(E)
        intensity = intensity.permute(2, 0, 1)
        return intensity / 16

    def initModel(self, Object, Pupil, Ledarray, defocus_distance, device, target=None):
        o_r = torch.tensor(np.real(Object.fourier_distribution))
        o_i = torch.tensor(np.imag(Object.fourier_distribution))
        zer = torch.tensor(Pupil.zernikecoefficient)
        de = torch.tensor(defocus_distance)
        o_r = o_r.type(self.config.PARAM_CLASS)
        o_i = o_i.type(self.config.PARAM_CLASS)
        zer = zer.type(self.config.PARAM_CLASS)
        de = de.type(self.config.PARAM_CLASS)
        self.Or.weights.data = o_r.to(device)
        self.Oi.weights.data = o_i.to(device)
        self.Pupil.weights.data = zer.to(device)
        self.Defocus.weight.data = de.to(device)


class Optimization:

    def __init__(self, model: FPMN, optimizer, config):
        self.config = config
        self.loss_fn = nn.L1Loss()
        self.model = model
        self.optimizer = optimizer
        self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.95)
        if self.config.parallel:
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.config.arraysize ** 2 / self.config.batch_size, gamma=0.95)
            if self.config.capture_size == 2048:
                self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.config.arraysize ** 2 * 30 / self.config.batch_size, gamma=0.95)
        if self.config.batch_size == 1:
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1 * 121, gamma=0.95)
        self.loss_list = []

    def test(self, ledarray):
        device = self.config.device
        arraysize = self.config.arraysize
        input = torch.tensor(ledarray.numxy_center).to(device)
        predict = []
        for i in range(arraysize ** 2):
            output = self.model(input[i], i).detach()
            predict.append(output)
        return predict

    def balanced_sampling(self, total_numbers, batch_size, n_times):
        numbers = list(range(0, total_numbers))
        num_picks_per_number = int(np.ceil(n_times * batch_size / len(numbers)))
        extended_list = numbers * num_picks_per_number
        if len(extended_list) > n_times * batch_size:
            extended_list = extended_list[:n_times * batch_size]
        random.shuffle(extended_list)
        batches = [extended_list[i * batch_size:(i + 1) * batch_size] for i in range(n_times)]
        return batches

    def train_for_test(self, ledarray, in_measurement, parallel=False):
        device = self.config.device
        num_epoch = self.config.num_epoch
        num_iter = self.config.arraysize ** 2
        optimizer = self.optimizer
        scheduler = self.scheduler
        target = in_measurement
        input = torch.tensor(ledarray.numxy_center).to(device)
        batch_size = self.config.batch_size
        batches = self.balanced_sampling(total_numbers=self.config.arraysize ** 2, batch_size=batch_size, n_times=self.config.num_epoch)
        for epoch in range(1, num_epoch + 1):
            random_indices = batches[epoch - 1]
            input_sample = [input[i] for i in random_indices]
            target_sample = [target[i] for i in random_indices]
            output = self.model.parallel_forward(input_sample)
            target_sample = torch.stack(target_sample, dim=0)
            loss = self.loss_fn(output, target_sample)
            optimizer.zero_grad()
            loss.backward(retain_graph=True)
            optimizer.step()
            running_loss = loss.item()
            self.loss_list.append(running_loss)
            scheduler.step()
        return self.loss_list


def add_gaussian_noise(images, mean=0.0, std=0.1, device='cuda'):
    noisy_images = []
    for image in images:
        max_value = torch.max(image).item()
        min_value = torch.min(image).item()
        noise = torch.randn(image.size()) * (max_value * std / 50) + mean
        noisy_image = image + noise.to(device)
        noisy_images.append(noisy_image.clamp(min_value, max_value))
    return noisy_images


def zero_out_dark_pixels(file_path, percentage):
    image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('Image not found or invalid image format')
    total_pixels = image.size
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    cumulative_hist = hist.cumsum()
    threshold_pixel = np.searchsorted(cumulative_hist, total_pixels * (percentage / 100.0))
    modified_image = np.where(image <= threshold_pixel, 0, image)
    return modified_image
