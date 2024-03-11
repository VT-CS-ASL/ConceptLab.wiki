## How the model is trained
1. It uses positive prompt to get images from prior diffusion
2. It will use negative prompts from the BLIP which will tell the images object name like dogs or cats
3. The train part will combine the loss function with positive loss and negative loss
    - `loss = 0.5 * (mean_neg_cosine + max_neg_cosine) + self.cfg.pos_to_neg_loss_factor * pos_loss`
    - the pos loss will get from `1 - cosine similarity`
    - the neg loss will get from `cosine similarity`
4. To ensure that negative images appear less frequently in the prompts we provide, such as `pet`, and that positive images are more prevalent in the given prompts.

## Trainable parameters
It's `clip_model.token_embedding` which is for text features.