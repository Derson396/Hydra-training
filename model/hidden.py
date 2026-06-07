import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from options import HiDDenConfiguration
from model.discriminator import Discriminator
from model.encoder_decoder import EncoderDecoder
from vgg_loss import VGGLoss
from noise_layers.noiser import Noiser


class Hidden:
    def __init__(self, configuration: HiDDenConfiguration, device: torch.device, noiser: Noiser, tb_logger):
        """
        :param configuration: Configuration for the net, such as the size of the input image, number of channels in the intermediate layers, etc.
        :param device: torch.device object, CPU or GPU
        :param noiser: Object representing stacked noise layers.
        :param tb_logger: Optional TensorboardX logger object, if specified -- enables Tensorboard logging
        """
        super(Hidden, self).__init__()

        self.encoder_decoder = EncoderDecoder(configuration, noiser).to(device)
        self.discriminator = Discriminator(configuration).to(device)
        self.optimizer_enc_dec = torch.optim.Adam(self.encoder_decoder.parameters())
        self.optimizer_discrim = torch.optim.Adam(self.discriminator.parameters())

        if configuration.use_vgg:
            self.vgg_loss = VGGLoss(3, 1, False)
            self.vgg_loss.to(device)
        else:
            self.vgg_loss = None

        self.config = configuration
        self.device = device
        self.use_amp = bool(getattr(configuration, 'enable_fp16', False)) and device.type == 'cuda'
        self.scaler = GradScaler('cuda', enabled=self.use_amp)

        self.bce_with_logits_loss = nn.BCEWithLogitsLoss().to(device)
        self.mse_loss = nn.MSELoss().to(device)
        self.majority_loss_weight = float(getattr(configuration, 'majority_loss', 0.0))
        self.seam_loss_weight = float(getattr(configuration, 'seam_loss', 0.0))

        # Defined the labels used for training the discriminator/adversarial loss
        self.cover_label = 1
        self.encoded_label = 0

        self.tb_logger = tb_logger
        if tb_logger is not None:
            from tensorboard_logger import TensorBoardLogger
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            encoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/encoder_out'))
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            decoder_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/decoder_out'))
            discrim_final = self.discriminator._modules['linear']
            discrim_final.weight.register_hook(tb_logger.grad_hook_by_name('grads/discrim_out'))

    def _majority_consistency_loss(self, messages):
        block_probs = getattr(self.encoder_decoder.decoder, 'last_block_probs', None)
        if block_probs is None:
            return messages.new_tensor(0.0)
        target = messages.unsqueeze(1).expand(-1, block_probs.shape[1], -1)
        return self.mse_loss(block_probs, target)

    def _image_reconstruction_loss(self, images, encoded_images):
        if self.vgg_loss is None:
            return self.mse_loss(encoded_images, images)

        vgg_on_cov = self.vgg_loss(images)
        vgg_on_enc = self.vgg_loss(encoded_images)
        return self.mse_loss(vgg_on_cov, vgg_on_enc)

    def _block_seam_loss(self, images, encoded_images):
        block_size = max(int(getattr(self.config, 'block_size', 0)), 0)
        if block_size <= 0:
            return images.new_tensor(0.0)

        residual = encoded_images - images
        seam_losses = []

        if residual.shape[3] > block_size and residual.shape[3] % block_size == 0:
            seam_cols = torch.arange(block_size, residual.shape[3], block_size, device=residual.device)
            if seam_cols.numel() > 0:
                left = residual[:, :, :, seam_cols - 1]
                right = residual[:, :, :, seam_cols]
                seam_losses.append((right - left).pow(2).mean())

        if residual.shape[2] > block_size and residual.shape[2] % block_size == 0:
            seam_rows = torch.arange(block_size, residual.shape[2], block_size, device=residual.device)
            if seam_rows.numel() > 0:
                top = residual[:, :, seam_rows - 1, :]
                bottom = residual[:, :, seam_rows, :]
                seam_losses.append((bottom - top).pow(2).mean())

        if not seam_losses:
            return residual.new_tensor(0.0)

        return torch.stack(seam_losses).mean()


    def train_on_batch(self, batch: list):
        """
        Trains the network on a single batch consisting of images and messages
        :param batch: batch of training data, in the form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        images, messages = batch

        batch_size = images.shape[0]
        self.encoder_decoder.train()
        self.discriminator.train()
        with torch.enable_grad():
            # ---------------- Train the discriminator -----------------------------
            self.optimizer_discrim.zero_grad()
            with autocast('cuda', enabled=self.use_amp):
                d_on_cover = self.discriminator(images)
                # BCEWithLogitsLoss expects float targets with the same shape/dtype as logits.
                d_target_label_cover = torch.full_like(d_on_cover, self.cover_label)
                d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)
            self.scaler.scale(d_loss_on_cover).backward()

            # train on fake
            with autocast('cuda', enabled=self.use_amp):
                encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)
                d_on_encoded = self.discriminator(encoded_images.detach())
                d_target_label_encoded = torch.full_like(d_on_encoded, self.encoded_label)
                d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)

            self.scaler.scale(d_loss_on_encoded).backward()
            self.scaler.step(self.optimizer_discrim)

            # --------------Train the generator (encoder-decoder) ---------------------
            self.optimizer_enc_dec.zero_grad()
            with autocast('cuda', enabled=self.use_amp):
                # target label for encoded images should be 'cover', because we want to fool the discriminator
                d_on_encoded_for_enc = self.discriminator(encoded_images)
                g_target_label_encoded = torch.full_like(d_on_encoded_for_enc, self.cover_label)
                g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)

                g_loss_enc = self._image_reconstruction_loss(images, encoded_images)
                g_loss_dec = self.mse_loss(decoded_messages, messages)
                g_loss_majority = self._majority_consistency_loss(messages)
                g_loss_seam = self._block_seam_loss(images, encoded_images)
                g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                         + self.config.decoder_loss * g_loss_dec \
                         + self.majority_loss_weight * g_loss_majority \
                         + self.seam_loss_weight * g_loss_seam

            self.scaler.scale(g_loss).backward()
            self.scaler.step(self.optimizer_enc_dec)
            self.scaler.update()

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'dec_mse        ': g_loss_dec.item(),
            'majority_mse   ': g_loss_majority.item(),
            'seam_mse       ': g_loss_seam.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item()
        }
        return losses, (encoded_images, noised_images, decoded_messages)

    def validate_on_batch(self, batch: list):
        """
        Runs validation on a single batch of data consisting of images and messages
        :param batch: batch of validation data, in form [images, messages]
        :return: dictionary of error metrics from Encoder, Decoder, and Discriminator on the current batch
        """
        # if TensorboardX logging is enabled, save some of the tensors.
        if self.tb_logger is not None:
            encoder_final = self.encoder_decoder.encoder._modules['final_layer']
            self.tb_logger.add_tensor('weights/encoder_out', encoder_final.weight)
            decoder_final = self.encoder_decoder.decoder._modules['linear']
            self.tb_logger.add_tensor('weights/decoder_out', decoder_final.weight)
            discrim_final = self.discriminator._modules['linear']
            self.tb_logger.add_tensor('weights/discrim_out', discrim_final.weight)

        images, messages = batch

        batch_size = images.shape[0]

        self.encoder_decoder.eval()
        self.discriminator.eval()
        with torch.no_grad():
            with autocast('cuda', enabled=self.use_amp):
                d_on_cover = self.discriminator(images)
                d_target_label_cover = torch.full_like(d_on_cover, self.cover_label)
                d_loss_on_cover = self.bce_with_logits_loss(d_on_cover, d_target_label_cover)

                encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

                d_on_encoded = self.discriminator(encoded_images)
                d_target_label_encoded = torch.full_like(d_on_encoded, self.encoded_label)
                d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, d_target_label_encoded)

                d_on_encoded_for_enc = self.discriminator(encoded_images)
                g_target_label_encoded = torch.full_like(d_on_encoded_for_enc, self.cover_label)
                g_loss_adv = self.bce_with_logits_loss(d_on_encoded_for_enc, g_target_label_encoded)

                g_loss_enc = self._image_reconstruction_loss(images, encoded_images)
                g_loss_dec = self.mse_loss(decoded_messages, messages)
                g_loss_majority = self._majority_consistency_loss(messages)
                g_loss_seam = self._block_seam_loss(images, encoded_images)
                g_loss = self.config.adversarial_loss * g_loss_adv + self.config.encoder_loss * g_loss_enc \
                         + self.config.decoder_loss * g_loss_dec \
                         + self.majority_loss_weight * g_loss_majority \
                         + self.seam_loss_weight * g_loss_seam

        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        bitwise_avg_err = np.sum(np.abs(decoded_rounded - messages.detach().cpu().numpy())) / (
                batch_size * messages.shape[1])

        losses = {
            'loss           ': g_loss.item(),
            'encoder_mse    ': g_loss_enc.item(),
            'dec_mse        ': g_loss_dec.item(),
            'majority_mse   ': g_loss_majority.item(),
            'seam_mse       ': g_loss_seam.item(),
            'bitwise-error  ': bitwise_avg_err,
            'adversarial_bce': g_loss_adv.item(),
            'discr_cover_bce': d_loss_on_cover.item(),
            'discr_encod_bce': d_loss_on_encoded.item()
        }
        return losses, (encoded_images, noised_images, decoded_messages)

    def to_stirng(self):
        return '{}\n{}'.format(str(self.encoder_decoder), str(self.discriminator))
