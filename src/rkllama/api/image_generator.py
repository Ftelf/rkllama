# Copyright 2025 Stanford University Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# DISCLAIMER: This code is strongly influenced by https://github.com/pesser/pytorch_diffusion
# and https://github.com/hojonathanho/diffusion

from typing import List, Optional
import numpy as np
import json
import time
import os
from PIL import Image

import torch
from transformers import CLIPTokenizer

from diffusers.schedulers import LCMScheduler
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

import logging
logging.basicConfig()
logger = logging.getLogger(__name__)

from rknnlite.api import RKNNLite

from .rknn_load import load_rknn_file


class RKNN2Model:
    """An RKNN model directory with model.rknn and config.json. A call loads the model if it is not
    loaded. To save memory, it also unloads the model after a successful inference, unless
    unload_after_first_call is False."""

    def __init__(self, model_dir : str, unload_after_first_call : bool = True):
        assert os.path.exists(model_dir) and os.path.exists(os.path.join(model_dir, "model.rknn"))
        
        self.model_dir = os.path.join(model_dir, "model.rknn")
        self.config = json.load(open(os.path.join(model_dir, "config.json")))
        
        self.rknnlite = RKNNLite()
        
        self.loaded = False
        self.unload_after_first_call = unload_after_first_call


    def __call__(self, **kwargs) -> List[np.ndarray]:
        """The order of the arguments is the order of the model inputs. Their names have no effect.
        Raises RuntimeError if the load fails or if rknnlite returns no outputs."""
        if not self.loaded:
            self.load_model()      
        
        input_list = [value for key, value in kwargs.items()]
        input_list_np = []
        for input in input_list:
            # rknnlite refuses float64 inputs
            if isinstance(input, np.ndarray):
                input_np = input.astype(np.float32, copy=False) if np.issubdtype(input.dtype, np.floating) else input
                input_list_np.append(input_np)
            else:
                input_np = input.detach().cpu().numpy().astype(np.float32)
                input_list_np.append(input_np)

        results = self.rknnlite.inference(inputs=input_list_np, data_format='nchw')
        if results is None:
            raise RuntimeError("RKNN inference returned no outputs.")

        if self.unload_after_first_call:
           self.unload_model()
        
        return results

    
    def load_model(self):
        
        logger.info(f"Loading model: {self.model_dir}")
        
        start = time.time()
        
        load_rknn_file(self.rknnlite, self.model_dir)
        
        load_time = time.time() - start
        
        logger.info(f"Load Done. Took {load_time:.1f} seconds.")
        
        self.loaded = True

    
    def unload_model(self):
        
        logger.info(f"Unloading model: {self.model_dir}")
        
        start = time.time()
        
        self.rknnlite.release()
        
        load_time = time.time() - start
        
        logger.info(f"Unload Done. Took {load_time:.1f} seconds.")
        
        self.loaded = False


class RKNNLatentConsistencyModelPipeline(DiffusionPipeline):
    """LatentConsistencyModelPipeline of diffusers with RKNN2Model objects in place of torch models.
    The numpy parts follow LatentConsistencyPipelineMixin of Optimum 1.22.0
    (optimum/pipelines/diffusers/pipeline_latent_consistency.py). tokenizer_2 and text_encoder_2 are
    None for a model with one text encoder."""

    def __init__(
        self,
        vae_decoder: RKNN2Model,
        text_encoder: RKNN2Model,
        tokenizer: CLIPTokenizer,
        unet: RKNN2Model,
        scheduler: LCMScheduler,
        tokenizer_2: CLIPTokenizer,
        text_encoder_2: Optional[RKNN2Model] = None
    ):
        super().__init__()

        self.register_modules(
            vae_decoder=vae_decoder,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            tokenizer_2 = tokenizer_2,
            text_encoder_2 = text_encoder_2,
        )
        
        self.unet = unet
        self.vae_decoder = vae_decoder
        self.tokenizer = tokenizer
        self.tokenizer_2 = tokenizer_2
        self.text_encoder = text_encoder
        self.text_encoder_2 = text_encoder_2
        self.vae_scale_factor = 2 ** (len(self.vae_decoder.config["block_out_channels"]) - 1) if getattr(self, "vae_decoder", None) else 8

    # Adapted from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.encode_prompt
    def encode_prompt(self, prompt, device):
        """Returns the output list of text_encoder, and the output list of text_encoder_2 or None."""

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer.batch_decode(
                untruncated_ids[:, self.tokenizer.model_max_length - 1 : -1]
            )
            logger.warning(
                "The following part of your input was truncated because CLIP can only handle sequences up to"
                f" {self.tokenizer.model_max_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder(input_ids=text_input_ids.to(device).numpy().astype(np.float32))

        text_embeds = None

        if self.text_encoder_2:
            text_inputs_2 = self.tokenizer_2(
                prompt,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids_2 = text_inputs_2.input_ids
            untruncated_ids_2 = self.tokenizer_2(prompt, padding="longest", return_tensors="pt").input_ids

            if untruncated_ids_2.shape[-1] >= text_input_ids_2.shape[-1] and not torch.equal(
                text_input_ids_2, untruncated_ids_2
            ):
                removed_text_2 = self.tokenizer_2.batch_decode(
                    untruncated_ids_2[:, self.tokenizer_2.model_max_length - 1 : -1]
                )
                logger.warning(
                    "The following part of your input was truncated because CLIP can only handle sequences up to"
                    f" {self.tokenizer_2.model_max_length} tokens: {removed_text_2}"
                )

            text_embeds = self.text_encoder_2(input_ids=text_input_ids_2.to(device).numpy().astype(np.float32))

        return prompt_embeds, text_embeds

    # Adapted from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_latents
    def prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, generator):
        shape = (batch_size, num_channels_latents, height // self.vae_scale_factor, width // self.vae_scale_factor)
        if isinstance(generator, np.random.RandomState):
            latents = generator.randn(*shape).astype(dtype)
        elif isinstance(generator, torch.Generator):
            latents = torch.randn(*shape, generator=generator).numpy().astype(dtype)
        else:
            raise ValueError(
                f"Expected `generator` to be of type `np.random.RandomState` or `torch.Generator`, but got"
                f" {type(generator)}."
            )

        latents = latents * np.float64(self.scheduler.init_noise_sigma)
        return latents

    
    def get_guidance_scale_embedding(self, w, embedding_dim=512, dtype=None):
        """See https://github.com/google-research/vdm/blob/dc27b98a554f65cdc654b800da5aa1846545d41b/model_vdm.py#L298"""
        w = w * 1000
        half_dim = embedding_dim // 2
        emb = np.log(10000.0) / (half_dim - 1)
        emb = np.exp(np.arange(half_dim, dtype=dtype) * -emb)
        emb = w[:, None] * emb[None, :]
        emb = np.concatenate([np.sin(emb), np.cos(emb)], axis=1)

        if embedding_dim % 2 == 1:
            emb = np.pad(emb, [(0, 0), (0, 1)])

        assert emb.shape == (w.shape[0], embedding_dim)
        return emb

    @torch.no_grad()
    def __call__(self, prompt, height, width, num_inference_steps, guidance_scale, generator):
        """Returns the list of the images. LatentConsistencyModelPipeline.__call__ of diffusers describes
        the arguments. Here:
        - prompt is a text or a list of texts, with one image for each text.
        - generator gives only the initial latents. The noise between two steps comes from the global
          torch generator."""

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        batch_size = len(prompt) if isinstance(prompt, list) else 1
        device = self._execution_device

        # No negative prompt: guided distillation trains an LCM with "" as the unconditional prompt
        # (diffusers, LatentConsistencyModelPipeline.__call__)
        start_time = time.time()
        prompt_embeds_np, text_embeds_np = self.encode_prompt(prompt, device)
        encode_prompt_time = time.time() - start_time
        logger.debug(f"Prompt encoding time: {encode_prompt_time:.2f}s")
        
        prompt_embeds = prompt_embeds_np[0]
        text_embeds = text_embeds_np[0] if text_embeds_np else None

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        num_channels_latents = self.unet.config["in_channels"]
        latents = self.prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            generator,
        )

        timestep_dtype = np.int64

        # The scale of the LCM paper is 1 lower (diffusers, LatentConsistencyModelPipeline.__call__)
        w = np.full(batch_size, guidance_scale - 1, dtype=prompt_embeds.dtype)
        w_embedding = self.get_guidance_scale_embedding(
            w, embedding_dim=self.unet.config["time_cond_proj_dim"], dtype=prompt_embeds.dtype
        )

        if self.text_encoder_2:
            # The original size, the top left corner of the crop, and the target size
            time_ids = torch.tensor([[height, width, 0, 0, height, width]], dtype=torch.float32)
            time_ids = time_ids.to(device).repeat(batch_size, 1)

        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        
        inference_start = time.time()
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                timestep = np.array([t], dtype=timestep_dtype)

                if self.text_encoder_2:
                   hidden_state = np.concatenate([prompt_embeds, text_embeds_np[1]], axis=-1)

                   model_pred = self.unet(
                      sample=latents,
                      timestep=timestep,
                      encoder_hidden_states=hidden_state,
                      timestep_cond=w_embedding,
                      time_ids=time_ids,
                      text_embeds=text_embeds,  
                   )[0]
                
                else:
                   model_pred = self.unet(
                      sample=latents,
                      timestep=timestep,
                      encoder_hidden_states=prompt_embeds,
                      timestep_cond=w_embedding
                   )[0]
                
                latents, denoised = self.scheduler.step(torch.from_numpy(model_pred), t, torch.from_numpy(latents), return_dict=False)
                latents, denoised = latents.numpy(), denoised.numpy()
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()
        
        inference_time = time.time() - inference_start
        logger.debug(f"Inference time: {inference_time:.2f}s")

        # generate_image creates the UNet with unload_after_first_call=False
        self.unet.unload_model()

        decode_start = time.time()
        denoised /= self.vae_decoder.config["scaling_factor"]
        image = np.concatenate(
            [self.vae_decoder(latent_sample=denoised[i : i + 1])[0] for i in range(denoised.shape[0])]
        )
        images = self.postprocess(image)
        decode_time = time.time() - decode_start

        total_time = time.time() - start_time
        logger.info(f"Image Done. Took {total_time:.1f} seconds, {decode_time:.1f} of them for the decoding.")

        return images


    @staticmethod
    def postprocess(image: np.ndarray):
        image = np.clip(image / 2 + 0.5, 0, 1).transpose((0, 2, 3, 1))
        return [Image.fromarray(pixels) for pixels in (image * 255).round().astype("uint8")]


def _clip_tokenizer(model_dir, folder, repo):
    path = os.path.join(model_dir, folder)
    if os.path.isdir(path):
        missing = [name for name in ("merges.txt", "vocab.json", "tokenizer_config.json")
                   if not os.path.isfile(os.path.join(path, name))]
        if missing:
            raise FileNotFoundError(f"The folder {folder} of the image model has no {', '.join(missing)}")
        logger.info(f"Loading {folder} from the model folder")
        return CLIPTokenizer.from_pretrained(path)
    logger.info(f"Loading {folder} of {repo} from Hugging Face or its cache")
    return CLIPTokenizer.from_pretrained(repo, subfolder=folder)


def generate_image(model_dir, prompt, size, seed, num_inference_steps, guidance_scale):
    logger.info(f"Setting random seed to {seed}")

    scheduler_config_path = os.path.join(model_dir, "scheduler/scheduler_config.json")
    with open(scheduler_config_path, "r") as f:
        scheduler_config = json.load(f)
    user_specified_scheduler = LCMScheduler.from_config(scheduler_config)

    logger.debug(f"Scheduler: {user_specified_scheduler}")

    if os.path.exists(os.path.join(model_dir, "text_encoder_2")):
        logger.info(f"Running LCM SSD1B")
        pipe = RKNNLatentConsistencyModelPipeline(
	        scheduler=user_specified_scheduler,
            vae_decoder=RKNN2Model(os.path.join(model_dir, "vae_decoder")),
            unet=RKNN2Model(os.path.join(model_dir, "unet"), False),
            text_encoder=RKNN2Model(os.path.join(model_dir, "text_encoder")),
            text_encoder_2=RKNN2Model(os.path.join(model_dir, "text_encoder_2")),
            tokenizer=_clip_tokenizer(model_dir, "tokenizer", "stabilityai/stable-diffusion-xl-base-1.0"),
            tokenizer_2=_clip_tokenizer(model_dir, "tokenizer_2", "stabilityai/stable-diffusion-xl-base-1.0"),
        )
    else:
        logger.info(f"Running LCM SD 1.5")
        pipe = RKNNLatentConsistencyModelPipeline(
            scheduler=user_specified_scheduler,
            vae_decoder=RKNN2Model(os.path.join(model_dir, "vae_decoder")),
            unet=RKNN2Model(os.path.join(model_dir, "unet"), False),
            text_encoder=RKNN2Model(os.path.join(model_dir, "text_encoder")),
            text_encoder_2=None,
            tokenizer=_clip_tokenizer(model_dir, "tokenizer", "SimianLuo/LCM_Dreamshaper_v7"),
            tokenizer_2=None,
        )

    # The scheduler draws the noise between two steps from the global torch generator
    torch.manual_seed(seed)

    logger.info("Beginning image generation.")
    images = pipe(
        prompt=prompt,
        height=int(size.split("x")[1]),
        width=int(size.split("x")[0]),
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=np.random.RandomState(seed),
    )

    return images[0]
