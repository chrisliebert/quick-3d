use std::any::Any;
use std::cell::RefCell;

const GENERATION_MASK: u32 = 0x000f_ffff;
const SLOT_BITS: u32 = 29;
const SLOT_MASK: u64 = (1 << SLOT_BITS) - 1;
const GENERATION_SHIFT: u32 = SLOT_BITS;
const KIND_SHIFT: u32 = SLOT_BITS + GENERATION_MASK.count_ones();

pub(crate) const DISPLAY: u8 = 1;
pub(crate) const CAMERA: u8 = 2;
pub(crate) const DB_LOADER: u8 = 3;
pub(crate) const EVENT_BUFFER: u8 = 4;
pub(crate) const MOUSE: u8 = 5;
pub(crate) const CONSOLE_INPUT: u8 = 6;
pub(crate) const RENDERER: u8 = 7;
pub(crate) const SHADER: u8 = 8;

struct Slot {
    generation: u32,
    value: Option<(u8, Box<dyn Any>)>,
}

#[derive(Default)]
struct Registry {
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
}

impl Registry {
    fn insert<T: 'static>(&mut self, kind: u8, value: T) -> u64 {
        let index = match self.free_slots.pop() {
            Some(index) => index,
            None => {
                assert!(
                    self.slots.len() < SLOT_MASK as usize,
                    "quick3d FFI handle table exhausted"
                );
                let index =
                    u32::try_from(self.slots.len()).expect("quick3d FFI handle table exhausted");
                self.slots.push(Slot {
                    generation: 1,
                    value: None,
                });
                index
            }
        };
        let slot = &mut self.slots[index as usize];
        slot.value = Some((kind, Box::new(value)));
        encode(kind, slot.generation, index)
    }

    fn get<T: 'static>(&self, handle: u64, kind: u8) -> Option<&T> {
        let (index, generation) = decode(handle, kind)?;
        let slot = self.slots.get(index as usize)?;
        if slot.generation != generation {
            return None;
        }
        let (actual_kind, value) = slot.value.as_ref()?;
        (*actual_kind == kind)
            .then_some(value)
            .and_then(|value| value.downcast_ref())
    }

    fn get_mut<T: 'static>(&mut self, handle: u64, kind: u8) -> Option<&mut T> {
        let (index, generation) = decode(handle, kind)?;
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation != generation {
            return None;
        }
        let (actual_kind, value) = slot.value.as_mut()?;
        (*actual_kind == kind)
            .then_some(value)
            .and_then(|value| value.downcast_mut())
    }

    fn remove<T: 'static>(&mut self, handle: u64, kind: u8) -> Option<T> {
        let (index, generation) = decode(handle, kind)?;
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation != generation {
            return None;
        }
        let (actual_kind, value) = slot.value.take()?;
        if actual_kind != kind {
            slot.value = Some((actual_kind, value));
            return None;
        }
        let value = value.downcast::<T>().ok()?;
        if slot.generation < GENERATION_MASK {
            slot.generation += 1;
            self.free_slots.push(index);
        }
        Some(*value)
    }
}

thread_local! {
    static REGISTRY: RefCell<Registry> = RefCell::new(Registry::default());
}

fn encode(kind: u8, generation: u32, index: u32) -> u64 {
    ((kind as u64) << KIND_SHIFT) | ((generation as u64) << GENERATION_SHIFT) | (index as u64 + 1)
}

fn decode(handle: u64, expected_kind: u8) -> Option<(u32, u32)> {
    let kind = ((handle >> KIND_SHIFT) & 0x0f) as u8;
    let generation = ((handle >> GENERATION_SHIFT) as u32) & GENERATION_MASK;
    let encoded_index = handle & SLOT_MASK;
    if handle >> 53 != 0 || kind != expected_kind || generation == 0 || encoded_index == 0 {
        return None;
    }
    Some((u32::try_from(encoded_index - 1).ok()?, generation))
}

pub(crate) fn insert<T: 'static>(kind: u8, value: T) -> u64 {
    REGISTRY.with(|registry| registry.borrow_mut().insert(kind, value))
}

pub(crate) fn with<T: 'static, R>(handle: u64, kind: u8, f: impl FnOnce(&T) -> R) -> Option<R> {
    REGISTRY.with(|registry| {
        let registry = registry.borrow();
        registry.get::<T>(handle, kind).map(f)
    })
}

pub(crate) fn with_mut<T: 'static, R>(
    handle: u64,
    kind: u8,
    f: impl FnOnce(&mut T) -> R,
) -> Option<R> {
    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.get_mut::<T>(handle, kind).map(f)
    })
}

pub(crate) fn remove<T: 'static>(handle: u64, kind: u8) -> Option<T> {
    REGISTRY.with(|registry| registry.borrow_mut().remove(handle, kind))
}

pub(crate) fn get_ptr<T: 'static>(handle: u64, kind: u8) -> Option<*const T> {
    REGISTRY.with(|registry| {
        let registry = registry.borrow();
        registry.get::<T>(handle, kind).map(std::ptr::from_ref)
    })
}

/// The pointer remains valid until this thread next mutates the handle registry.
/// Callers must not retain it across another FFI call that can create or free handles.
pub(crate) fn get_mut_ptr<T: 'static>(handle: u64, kind: u8) -> Option<*mut T> {
    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.get_mut::<T>(handle, kind).map(std::ptr::from_mut)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_reject_wrong_type_stale_and_double_frees() {
        const CAMERA: u8 = 2;
        const DISPLAY: u8 = 1;

        let handle = insert(CAMERA, String::from("camera"));
        assert!(handle < (1 << 53));
        assert_eq!(with::<String, _>(handle, DISPLAY, String::len), None);
        assert_eq!(with::<String, _>(handle, CAMERA, String::len), Some(6));
        assert_eq!(remove::<String>(handle, CAMERA).as_deref(), Some("camera"));
        assert_eq!(remove::<String>(handle, CAMERA), None);

        let replacement = insert(CAMERA, String::from("new"));
        assert_ne!(handle, replacement);
        assert_eq!(with::<String, _>(handle, CAMERA, String::len), None);
        assert_eq!(with::<String, _>(replacement, CAMERA, String::len), Some(3));
        remove::<String>(replacement, CAMERA);
    }

    #[test]
    fn handles_are_thread_local() {
        const CAMERA: u8 = 2;
        let handle = insert(CAMERA, String::from("owner-thread"));
        let other_thread =
            std::thread::spawn(move || with::<String, _>(handle, CAMERA, String::len));
        let other_thread = std::thread::spawn(move || with::<String, _>(handle, CAMERA, String::len));
        assert_eq!(other_thread.join().unwrap(), None);
        remove::<String>(handle, CAMERA);
    }
}
