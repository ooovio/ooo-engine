#pragma once

namespace ooovio {}

// Phased namespace alias (Issue #22): new callers may use `ooo::*` while existing
// `ooovio::*` symbols remain binary- and source-compatible during migration.
namespace ooo = ooovio;
