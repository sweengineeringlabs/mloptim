use mlautograd::{MlResult, Tensor, TensorId, tape};
use crate::api::optimizer::Optimizer;
use std::collections::HashMap;

/// AdamW optimizer (Loshchilov & Hutter, 2017).
///
/// Implements Adam with *decoupled* weight decay. Weight decay is applied
/// directly to the parameters before the adaptive update step.
pub struct AdamW {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    /// Global step counter (incremented once per `step()` call).
    t: u64,
    /// First moment estimates (mean of gradients).
    m: HashMap<TensorId, Vec<f32>>,
    /// Second moment estimates (mean of squared gradients).
    v: HashMap<TensorId, Vec<f32>>,
}

impl AdamW {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            t: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        }
    }

    pub fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_epsilon(mut self, epsilon: f32) -> Self {
        self.epsilon = epsilon;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [&mut Tensor]) -> MlResult<()> {
        self.t += 1;
        let t = self.t;
        let bias_correction1 = 1.0 - self.beta1.powi(t as i32);
        let bias_correction2 = 1.0 - self.beta2.powi(t as i32);
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;
        let decay_factor = 1.0 - self.learning_rate * self.weight_decay;

        for param in params.iter_mut() {
            if let Some(grad) = tape::grad(param) {
                let param_id = param.id();
                let param_shape = param.shape().to_vec();
                let numel = param.numel();

                let m_buf = self
                    .m
                    .entry(param_id)
                    .or_insert_with(|| vec![0.0f32; numel]);
                let v_buf = self
                    .v
                    .entry(param_id)
                    .or_insert_with(|| vec![0.0f32; numel]);

                let mut w_buf = param.to_vec();
                let grad_owned;
                let g_slice: &[f32] = match grad.data() {
                    Ok(s) if s.len() == numel => s,
                    _ => {
                        grad_owned = grad.to_vec();
                        &grad_owned
                    }
                };

                for i in 0..numel {
                    let g = g_slice[i];
                    let m_val = self.beta1 * m_buf[i] + one_minus_b1 * g;
                    let v_val = self.beta2 * v_buf[i] + one_minus_b2 * g * g;
                    m_buf[i] = m_val;
                    v_buf[i] = v_val;

                    let m_hat = m_val / bias_correction1;
                    let v_hat = v_val / bias_correction2;
                    let w_decayed = if self.weight_decay > 0.0 {
                        w_buf[i] * decay_factor
                    } else {
                        w_buf[i]
                    };
                    w_buf[i] = w_decayed - self.learning_rate * m_hat / (v_hat.sqrt() + self.epsilon);
                }

                let updated = Tensor::from_vec(w_buf, param_shape)?;
                param.update_data_from(&updated);
            }
        }

        Ok(())
    }

    fn lr(&self) -> f32 {
        self.learning_rate
    }

    fn set_lr(&mut self, lr: f32) {
        self.learning_rate = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adamw_new_defaults() {
        let adamw = AdamW::new(0.001);
        assert!((adamw.lr() - 0.001).abs() < f32::EPSILON);
        assert!((adamw.weight_decay - 0.01).abs() < f32::EPSILON);
    }

    #[test]
    fn test_adamw_with_betas() {
        let adamw = AdamW::new(0.001).with_betas(0.85, 0.99);
        assert!((adamw.beta1 - 0.85).abs() < f32::EPSILON);
        assert!((adamw.beta2 - 0.99).abs() < f32::EPSILON);
    }

    #[test]
    fn test_adamw_with_epsilon() {
        let adamw = AdamW::new(0.001).with_epsilon(1e-7);
        assert!((adamw.epsilon - 1e-7).abs() < 1e-12);
    }

    #[test]
    fn test_adamw_with_weight_decay() {
        let adamw = AdamW::new(0.001).with_weight_decay(0.05);
        assert!((adamw.weight_decay - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn test_adamw_set_lr() {
        let mut adamw = AdamW::new(0.001);
        adamw.set_lr(0.0001);
        assert!((adamw.lr() - 0.0001).abs() < f32::EPSILON);
    }

    #[test]
    fn test_adamw_lr_returns_learning_rate() {
        let adamw = AdamW::new(0.01);
        assert!((adamw.lr() - 0.01).abs() < f32::EPSILON);
    }
}
