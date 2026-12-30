#pragma once

#include "ooovio/rhi.h"
#include <memory>

namespace ooovio {

std::unique_ptr<IRHIDevice> CreateMetalRHIDevice();

} // namespace ooovio
