#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    Convergence(String),
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::InvalidInput(message.into()))
}

pub fn convergence<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Convergence(message.into()))
}

pub fn check_positive(v: f64, name: &str) -> Result<()> {
    if !(v > 0.0 && v.is_finite()) {
        return invalid(format!("{name} = {v} must be positive and finite"));
    }
    Ok(())
}

pub fn check_non_negative(v: f64, name: &str) -> Result<()> {
    if !(v >= 0.0 && v.is_finite()) {
        return invalid(format!("{name} = {v} must be finite and >= 0"));
    }
    Ok(())
}

pub fn check_unit_oc(v: f64, name: &str) -> Result<()> {
    if !(v > 0.0 && v <= 1.0 && v.is_finite()) {
        return invalid(format!("{name} = {v} must be in (0, 1]"));
    }
    Ok(())
}
