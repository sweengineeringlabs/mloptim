pub use crate::api::optimizer::Optimizer;
pub use crate::api::lr_scheduler::LRScheduler;
pub use crate::api::Validator;
pub use crate::core::optimizers::adam::Adam;
pub use crate::core::optimizers::adamw::AdamW;
pub use crate::core::optimizers::sgd::SGD;
pub use crate::core::optimizers::grad_clip::GradClipper;

#[inline]
pub fn clip_grad_norm(params: &[&mlautograd::Tensor], max_norm: f32) -> f32 {
    GradClipper::clip_grad_norm(params, max_norm)
}

#[inline]
pub fn clip_grad_value(params: &[&mlautograd::Tensor], clip_value: f32) {
    GradClipper::clip_grad_value(params, clip_value)
}
pub use crate::core::schedulers::step_lr::StepLR;
pub use crate::core::schedulers::cosine_annealing_lr::CosineAnnealingLR;
pub use crate::core::schedulers::warmup_cosine_scheduler::WarmupCosineScheduler;
