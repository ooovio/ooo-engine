#pragma once

#include "ooo/rhi.h"
#include <memory>

namespace ooo {

std::unique_ptr<IRHIDevice> CreateMetalRHIDevice();

} // namespace ooo
