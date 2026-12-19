"""ResUNet30 architecture for AudioSep (adapted from Audio-AGI/AudioSep, Apache-2.0)."""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import ISTFT, STFT, magphase


def init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn: nn.Module) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class Base:
    def spectrogram_phase(self, x: torch.Tensor, eps: float = 0.0):
        real, imag = self.stft(x)
        mag = torch.clamp(real ** 2 + imag ** 2, eps, np.inf) ** 0.5
        cos = real / mag
        sin = imag / mag
        return mag, cos, sin

    def wav_to_spectrogram_phase(self, x: torch.Tensor, eps: float = 1e-10):
        sp_list, cos_list, sin_list = [], [], []
        for channel in range(x.shape[1]):
            mag, cos, sin = self.spectrogram_phase(x[:, channel, :], eps=eps)
            sp_list.append(mag)
            cos_list.append(cos)
            sin_list.append(sin)
        return torch.cat(sp_list, dim=1), torch.cat(cos_list, dim=1), torch.cat(sin_list, dim=1)


class FiLM(nn.Module):
    def __init__(self, film_meta: Dict, condition_size: int):
        super().__init__()
        self.condition_size = condition_size
        self.modules, _ = self.create_film_modules(film_meta=film_meta, ancestor_names=[])

    def create_film_modules(self, film_meta: Dict, ancestor_names: list):
        modules = {}
        for module_name, value in film_meta.items():
            if isinstance(value, int):
                ancestor_names.append(module_name)
                unique_name = "->".join(ancestor_names)
                modules[module_name] = self.add_film_layer_to_module(value, unique_name)
            elif isinstance(value, dict):
                ancestor_names.append(module_name)
                modules[module_name], _ = self.create_film_modules(value, ancestor_names)
            ancestor_names.pop()
        return modules, ancestor_names

    def add_film_layer_to_module(self, num_features: int, unique_module_name: str):
        layer = nn.Linear(self.condition_size, num_features)
        init_layer(layer)
        self.add_module(name=unique_module_name, module=layer)
        return layer

    def forward(self, conditions: torch.Tensor):
        return self.calculate_film_data(conditions=conditions, modules=self.modules)

    def calculate_film_data(self, conditions: torch.Tensor, modules: Dict):
        film_data = {}
        for module_name, module in modules.items():
            if isinstance(module, nn.Module):
                film_data[module_name] = module(conditions)[:, :, None, None]
            elif isinstance(module, dict):
                film_data[module_name] = self.calculate_film_data(conditions, module)
        return film_data


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int], momentum: float, has_film: bool):
        super().__init__()
        padding = [kernel_size[0] // 2, kernel_size[1] // 2]
        self.bn1 = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=(1, 1), padding=padding, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=(1, 1), padding=padding, bias=False)
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))
            self.is_shortcut = True
        else:
            self.is_shortcut = False
        self.has_film = has_film
        self.init_weights()

    def init_weights(self) -> None:
        init_bn(self.bn1)
        init_bn(self.bn2)
        init_layer(self.conv1)
        init_layer(self.conv2)
        if self.is_shortcut:
            init_layer(self.shortcut)

    def forward(self, input_tensor: torch.Tensor, film_dict: Dict) -> torch.Tensor:
        b1 = film_dict["beta1"]
        b2 = film_dict["beta2"]
        x = self.conv1(F.leaky_relu_(self.bn1(input_tensor) + b1, negative_slope=0.01))
        x = self.conv2(F.leaky_relu_(self.bn2(x) + b2, negative_slope=0.01))
        if self.is_shortcut:
            return self.shortcut(input_tensor) + x
        return input_tensor + x


class EncoderBlockRes1B(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int], downsample: Tuple[int, int], momentum: float, has_film: bool):
        super().__init__()
        self.conv_block1 = ConvBlockRes(in_channels, out_channels, kernel_size, momentum, has_film)
        self.downsample = downsample

    def forward(self, input_tensor: torch.Tensor, film_dict: Dict):
        encoder = self.conv_block1(input_tensor, film_dict["conv_block1"])
        encoder_pool = F.avg_pool2d(encoder, kernel_size=self.downsample)
        return encoder_pool, encoder


class DecoderBlockRes1B(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int], upsample: Tuple[int, int], momentum: float, has_film: bool):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = upsample
        self.conv1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=self.stride, stride=self.stride, padding=(0, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.conv_block2 = ConvBlockRes(out_channels * 2, out_channels, kernel_size, momentum, has_film)
        self.bn2 = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.has_film = has_film
        self.init_weights()

    def init_weights(self) -> None:
        init_bn(self.bn1)
        init_layer(self.conv1)

    def forward(self, input_tensor: torch.Tensor, concat_tensor: torch.Tensor, film_dict: Dict) -> torch.Tensor:
        b1 = film_dict["beta1"]
        x = self.conv1(F.leaky_relu_(self.bn1(input_tensor) + b1))
        x = torch.cat((x, concat_tensor), dim=1)
        return self.conv_block2(x, film_dict["conv_block2"])


class ResUNet30_Base(nn.Module, Base):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        window_size = 2048
        hop_size = 320
        momentum = 0.01

        self.output_channels = output_channels
        self.target_sources_num = 1
        self.K = 3
        self.time_downsample_ratio = 2 ** 5

        self.stft = STFT(
            n_fft=window_size, hop_length=hop_size, win_length=window_size,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True,
        )
        self.istft = ISTFT(
            n_fft=window_size, hop_length=hop_size, win_length=window_size,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True,
        )
        self.bn0 = nn.BatchNorm2d(window_size // 2 + 1, momentum=momentum)
        self.pre_conv = nn.Conv2d(input_channels, 32, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)

        self.encoder_block1 = EncoderBlockRes1B(32, 32, (3, 3), (2, 2), momentum, True)
        self.encoder_block2 = EncoderBlockRes1B(32, 64, (3, 3), (2, 2), momentum, True)
        self.encoder_block3 = EncoderBlockRes1B(64, 128, (3, 3), (2, 2), momentum, True)
        self.encoder_block4 = EncoderBlockRes1B(128, 256, (3, 3), (2, 2), momentum, True)
        self.encoder_block5 = EncoderBlockRes1B(256, 384, (3, 3), (2, 2), momentum, True)
        self.encoder_block6 = EncoderBlockRes1B(384, 384, (3, 3), (1, 2), momentum, True)
        self.conv_block7a = EncoderBlockRes1B(384, 384, (3, 3), (1, 1), momentum, True)

        self.decoder_block1 = DecoderBlockRes1B(384, 384, (3, 3), (1, 2), momentum, True)
        self.decoder_block2 = DecoderBlockRes1B(384, 384, (3, 3), (2, 2), momentum, True)
        self.decoder_block3 = DecoderBlockRes1B(384, 256, (3, 3), (2, 2), momentum, True)
        self.decoder_block4 = DecoderBlockRes1B(256, 128, (3, 3), (2, 2), momentum, True)
        self.decoder_block5 = DecoderBlockRes1B(128, 64, (3, 3), (2, 2), momentum, True)
        self.decoder_block6 = DecoderBlockRes1B(64, 32, (3, 3), (2, 2), momentum, True)

        self.after_conv = nn.Conv2d(32, output_channels * self.K, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=True)
        self.init_weights()

    def init_weights(self) -> None:
        init_bn(self.bn0)
        init_layer(self.pre_conv)
        init_layer(self.after_conv)

    def feature_maps_to_wav(self, input_tensor: torch.Tensor, sp: torch.Tensor, sin_in: torch.Tensor, cos_in: torch.Tensor, audio_length: int) -> torch.Tensor:
        batch_size, _, time_steps, freq_bins = input_tensor.shape
        x = input_tensor.reshape(batch_size, self.target_sources_num, self.output_channels, self.K, time_steps, freq_bins)

        mask_mag = torch.sigmoid(x[:, :, :, 0, :, :])
        _mask_real = torch.tanh(x[:, :, :, 1, :, :])
        _mask_imag = torch.tanh(x[:, :, :, 2, :, :])
        _, mask_cos, mask_sin = magphase(_mask_real, _mask_imag)

        out_cos = cos_in[:, None, :, :, :] * mask_cos - sin_in[:, None, :, :, :] * mask_sin
        out_sin = sin_in[:, None, :, :, :] * mask_cos + cos_in[:, None, :, :, :] * mask_sin
        out_mag = F.relu_(sp[:, None, :, :, :] * mask_mag)

        out_real = out_mag * out_cos
        out_imag = out_mag * out_sin
        shape = (batch_size * self.target_sources_num * self.output_channels, 1, time_steps, freq_bins)
        wav = self.istft(out_real.reshape(shape), out_imag.reshape(shape), audio_length)
        return wav.reshape(batch_size, self.target_sources_num * self.output_channels, audio_length)

    def forward(self, mixtures: torch.Tensor, film_dict: Dict) -> Dict[str, torch.Tensor]:
        mag, cos_in, sin_in = self.wav_to_spectrogram_phase(mixtures)
        x = self.bn0(mag.transpose(1, 3)).transpose(1, 3)

        origin_len = x.shape[2]
        pad_len = int(np.ceil(origin_len / self.time_downsample_ratio)) * self.time_downsample_ratio - origin_len
        x = F.pad(x, pad=(0, 0, 0, pad_len))
        x = x[..., 0 : x.shape[-1] - 1]

        x = self.pre_conv(x)
        x1_pool, x1 = self.encoder_block1(x, film_dict["encoder_block1"])
        x2_pool, x2 = self.encoder_block2(x1_pool, film_dict["encoder_block2"])
        x3_pool, x3 = self.encoder_block3(x2_pool, film_dict["encoder_block3"])
        x4_pool, x4 = self.encoder_block4(x3_pool, film_dict["encoder_block4"])
        x5_pool, x5 = self.encoder_block5(x4_pool, film_dict["encoder_block5"])
        x6_pool, x6 = self.encoder_block6(x5_pool, film_dict["encoder_block6"])
        x_center, _ = self.conv_block7a(x6_pool, film_dict["conv_block7a"])
        x7 = self.decoder_block1(x_center, x6, film_dict["decoder_block1"])
        x8 = self.decoder_block2(x7, x5, film_dict["decoder_block2"])
        x9 = self.decoder_block3(x8, x4, film_dict["decoder_block3"])
        x10 = self.decoder_block4(x9, x3, film_dict["decoder_block4"])
        x11 = self.decoder_block5(x10, x2, film_dict["decoder_block5"])
        x12 = self.decoder_block6(x11, x1, film_dict["decoder_block6"])
        x = self.after_conv(x12)

        x = F.pad(x, pad=(0, 1))[:, :, 0:origin_len, :]
        separated = self.feature_maps_to_wav(x, sp=mag, sin_in=sin_in, cos_in=cos_in, audio_length=mixtures.shape[2])
        return {"waveform": separated}


def get_film_meta(module: nn.Module) -> Dict:
    film_meta = {}
    if hasattr(module, "has_film"):
        if module.has_film:
            film_meta["beta1"] = module.bn1.num_features
            film_meta["beta2"] = module.bn2.num_features
        else:
            film_meta["beta1"] = 0
            film_meta["beta2"] = 0
    for child_name, child_module in module.named_children():
        child_meta = get_film_meta(child_module)
        if len(child_meta) > 0:
            film_meta[child_name] = child_meta
    return film_meta


class ResUNet30(nn.Module):
    def __init__(self, input_channels: int = 1, output_channels: int = 1, condition_size: int = 512):
        super().__init__()
        self.base = ResUNet30_Base(input_channels=input_channels, output_channels=output_channels)
        self.film_meta = get_film_meta(module=self.base)
        self.film = FiLM(film_meta=self.film_meta, condition_size=condition_size)

    def forward(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        film_dict = self.film(conditions=input_dict["condition"])
        return self.base(mixtures=input_dict["mixture"], film_dict=film_dict)
