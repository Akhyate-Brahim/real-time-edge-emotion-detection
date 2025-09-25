# QCS Algorithm for Emotion Recognition

**QCS (Quadruplet Cross Similarity)** is a training strategy for image-based emotion recognition.  
It enhances feature learning by emphasizing discriminative cues and suppressing noise.

- **Quadruplet Setup**: Four inputs (anchor, positive, two negatives) processed with a shared backbone.  
- **Cross Similarity Attention (CSA)**: Computes similarity between feature pairs; strengthens same-class similarity, weakens different-class interference.  
- **Residual Distillation**: Refined features are distilled back into the backbone so that, at inference, only the base network is used.  
- **Inference**: Single branch backbone outputs features → classifier predicts emotion.  

**Key Idea**: QCS uses cross-branch similarity during training to learn robust, discriminative features, but inference stays lightweight.
