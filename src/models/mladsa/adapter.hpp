// src/models/mladsa/adapter.hpp - the adapter's factory, for the registry.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::mladsa {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::mladsa
