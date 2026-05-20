use std::{
    cell::RefCell,
    fmt,
    ops::{Add, Mul},
    rc::Rc,
};

#[derive(Clone, Copy)]
pub enum Op {
    NoOp,
    Add,
    Mul,
    ReLU,
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op_string = match self {
            Op::Add => "add",
            Op::Mul => "mul",
            Op::ReLU => "relu",
            Op::NoOp => "noop",
        };

        write!(f, "{}", op_string)
    }
}

#[derive(Clone)]
pub struct Value {
    inner: Rc<RefCell<ValueInner>>,
}

struct ValueInner {
    data: f32,
    grad: f32,
    children: Vec<Value>,
    backward: Option<fn(&ValueInner)>,
    op: Op,
}

impl Value {
    pub fn new(data: f32) -> Self {
        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data,
                grad: 0.0,
                children: vec![],
                backward: None,
                op: Op::NoOp,
            })),
        }
    }

    pub fn data(&self) -> f32 {
        self.inner.borrow().data
    }

    pub fn update(&self, data: f32) {
        self.inner.borrow_mut().data = data;
    }

    pub fn grad(&self) -> f32 {
        self.inner.borrow().grad
    }

    pub fn op(&self) -> Op {
        self.inner.borrow().op
    }

    pub fn zero_grad(&self) {
        self.inner.borrow_mut().grad = 0.0;
    }

    pub fn backward(&self) {
        self.inner.borrow_mut().grad = 1.0;

        let topo = self.topological_sort();
        for node in topo.iter().rev() {
            let inner = node.inner.borrow();
            if let Some(backward_fn) = inner.backward {
                backward_fn(&inner);
            }
        }
    }

    fn topological_sort(&self) -> Vec<Value> {
        let mut visited: Vec<*const RefCell<ValueInner>> = vec![];
        let mut order: Vec<Value> = vec![];
        self.build_topo(&mut visited, &mut order);
        order
    }

    fn build_topo(&self, visited: &mut Vec<*const RefCell<ValueInner>>, order: &mut Vec<Value>) {
        let ptr = Rc::as_ptr(&self.inner);
        if visited.contains(&ptr) {
            return;
        }
        visited.push(ptr);
        for child in &self.inner.borrow().children {
            child.build_topo(visited, order);
        }
        order.push(self.clone());
    }

    pub fn pow(&self, pow_val: f32) -> Value {
        let data = self.data().powf(pow_val);
        let tmp = Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data: pow_val,
                grad: 0.0,
                children: vec![],
                backward: None,
                op: Op::NoOp,
            })),
        };

        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data: data,
                grad: 0.0,
                children: vec![self.clone(), tmp],
                backward: Some(pow_backward),
                op: Op::ReLU,
            })),
        }
    }

    pub fn relu(&self) -> Value {
        let data = if self.data() > 0.0 { self.data() } else { 0.0 };

        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data: data,
                grad: 0.0,
                children: vec![self.clone()],
                backward: Some(relu_backward),
                op: Op::ReLU,
            })),
        }
    }
}

// Debugging purposes
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Var: value({}), grad({}), opp({})",
            self.data(),
            self.grad(),
            self.op()
        )
    }
}

// Add implementation
impl Add for &Value {
    type Output = Value;

    fn add(self, rhs: &Value) -> Value {
        let data = self.data() + rhs.data();
        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data,
                grad: 0.0,
                children: vec![self.clone(), rhs.clone()],
                backward: Some(add_backward),
                op: Op::Add,
            })),
        }
    }
}

impl Add for Value {
    type Output = Value;
    fn add(self, rhs: Value) -> Value {
        &self + &rhs
    }
}

impl Add<&Value> for Value {
    type Output = Value;
    fn add(self, rhs: &Value) -> Value {
        &self + rhs
    }
}

impl Add<Value> for &Value {
    type Output = Value;
    fn add(self, rhs: Value) -> Self::Output {
        self + &rhs
    }
}

// Nice little trick
impl Add<f32> for Value {
    type Output = Value;
    fn add(self, rhs: f32) -> Self::Output {
        let data = self.data() + rhs;
        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data,
                grad: 0.0,
                children: vec![self.clone()],
                backward: Some(add_backward),
                op: Op::Add,
            })),
        }
    }
}

impl Add<Value> for f32 {
    type Output = Value;
    fn add(self, rhs: Value) -> Self::Output {
        rhs + self
    }
}

// Mul implementation
impl Mul for &Value {
    type Output = Value;

    fn mul(self, rhs: Self) -> Value {
        let data = self.data() * rhs.data();
        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data,
                grad: 0.0,
                children: vec![self.clone(), rhs.clone()],
                backward: Some(mul_backward),
                op: Op::Mul,
            })),
        }
    }
}

// Nice little trick
impl Mul<f32> for Value {
    type Output = Value;
    fn mul(self, rhs: f32) -> Self::Output {
        let data = self.data() * rhs;
        Value {
            inner: Rc::new(RefCell::new(ValueInner {
                data,
                grad: 0.0,
                children: vec![self.clone(), Value::new(rhs)],
                backward: Some(mul_backward_scalar),
                op: Op::Mul,
            })),
        }
    }
}

impl Mul<Value> for f32 {
    type Output = Value;
    fn mul(self, rhs: Value) -> Self::Output {
        rhs * self
    }
}

fn add_backward(inner: &ValueInner) {
    for child in &inner.children {
        child.inner.borrow_mut().grad += inner.grad;
    }
}

fn mul_backward(inner: &ValueInner) {
    let a_data = inner.children[0].inner.borrow().data;
    let b_data = inner.children[1].inner.borrow().data;

    inner.children[0].inner.borrow_mut().grad += inner.grad * b_data;
    inner.children[1].inner.borrow_mut().grad += inner.grad * a_data;
}

fn mul_backward_scalar(inner: &ValueInner) {
    let b_data = inner.children[1].inner.borrow().data;

    inner.children[0].inner.borrow_mut().grad += inner.grad * b_data;
}

fn pow_backward(inner: &ValueInner) {
    // Assumption is that in pow, second value is going to be a negligible const
    // so we don't update the gradient
    let base_val = inner.children[0].inner.borrow().data;
    let pow_val = inner.children[1].inner.borrow().data;
    inner.children[0].inner.borrow_mut().grad +=
        inner.grad * pow_val * base_val.powf(pow_val - 1.0);
}

fn relu_backward(inner: &ValueInner) {
    let value = inner.data;
    inner.children[0].inner.borrow_mut().grad += if value > 0.0 { inner.grad } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_forward() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = a + b;
        assert_eq!(c.data(), 5.0);
    }

    #[test]
    fn test_add_backward() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = &a + &b;
        c.backward();
        assert_eq!(a.grad(), 1.0);
        assert_eq!(b.grad(), 1.0);
    }

    #[test]
    fn test_chained_add() {
        let a = Value::new(1.0);
        let b = Value::new(2.0);
        let c = Value::new(3.0);
        let d = (&a).add(&b).add(&c);
        d.backward();
        assert_eq!(d.data(), 6.0);
        assert_eq!(a.grad(), 1.0);
        assert_eq!(b.grad(), 1.0);
        assert_eq!(c.grad(), 1.0);
    }

    #[test]
    fn test_mul_forward() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = &a * &b;
        assert_eq!(c.data(), 6.0);
    }

    #[test]
    fn test_mul_backward() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = &a * &b;
        c.backward();
        assert_eq!(c.data(), 6.0);
        assert_eq!(a.grad(), 3.0);
        assert_eq!(b.grad(), 2.0);
    }

    #[test]
    fn test_square_mul_backward() {
        let a = Value::new(3.0);
        let b = &a * &a;
        b.backward();
        assert_eq!(b.data(), 9.0);
        assert_eq!(a.grad(), 6.0);
    }

    #[test]
    fn test_chained_mul_backward() {
        let a = Value::new(3.0);
        let b = Value::new(2.0);
        let c = Value::new(4.0);
        let d = &(&a * &b) * &c;

        d.backward();
        assert_eq!(d.data(), 24.0);
        assert_eq!(a.grad(), 8.0);
        assert_eq!(b.grad(), 12.0);
        assert_eq!(c.grad(), 6.0);
    }

    #[test]
    fn test_powf() {
        let a = Value::new(4.0);
        let p = 3.0;
        let b = a.pow(p);

        b.backward();
        assert_eq!(b.data(), 64.0);
        assert_eq!(a.grad(), 48.0);
    }

    #[test]
    fn test_relu() {
        let a = Value::new(4.0);
        let b = a.relu();

        b.backward();
        assert_eq!(b.data(), 4.0);
        assert_eq!(a.grad(), 1.0);

        let c = Value::new(-4.0);
        let d = c.relu();
        assert_eq!(d.data(), 0.0);
        assert_eq!(c.grad(), 0.0);
    }
}
