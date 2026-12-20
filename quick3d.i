/* Copyright (C) 2016-2026 Chris Liebert */

#ifndef _QUICK3D_I_
#define _QUICK3D_I_

#ifdef SWIG

%module quick3dwrapper

%{
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#include "quick3d.h"
#ifdef __cplusplus
}
#endif
%}

/*
 * quick3d.h contains the pure C ABI surface exported by quick3d (ash/Vulkan +
 * winit 0.30). Wrapped in extern "C" above so C++ SWIG modules link cleanly
 * against Rust #[no_mangle] pub extern "C" symbols.
 */
%include "quick3d.h"

#endif /* SWIG */

#endif /* _QUICK3D_I_ */
