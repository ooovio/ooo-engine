#pragma once

#include <string>
#include <vector>

namespace ooovio {

struct UhtPropertyDecl {
    std::string type_name;
    std::string prop_name;
    int line = 0;
    bool is_replicated = false;
};

struct UhtFunctionDecl {
    std::string func_name;
    std::string return_type;
    std::string params_with_defaults;
    std::string params_no_defaults;
    std::string arg_names;
    bool is_const = false;
    bool is_native_event = false;
    bool is_impl_event = false;
    bool is_rpc = false;
    bool with_validation = false;
    int line = 0;
};

struct UhtClassDecl {
    std::string class_name;
    std::string base_name;
    int generated_body_line = 0;
    bool is_interface_uclass = false;
    bool is_interface_body = false;
    bool has_replicated_props = false;
    bool declares_get_lifetime_replicated_props = false;
    std::string companion_uclass;
    std::vector<UhtPropertyDecl> properties;
    std::vector<UhtFunctionDecl> functions;
    std::vector<std::string> declared_impl_names;
};

struct UhtStructDecl {
    std::string struct_name;
    std::string base_name;
    int generated_body_line = 0;
    std::vector<UhtPropertyDecl> properties;
};

struct UhtResult {
    bool ok = false;
    bool generated = false;
    bool has_gen_cpp_body = false;
    std::string gen_cpp_path;
    std::vector<UhtClassDecl> classes;
    std::vector<UhtStructDecl> structs;
    std::string error;
};

// Parse a C++ header for UCLASS/USTRUCT/UINTERFACE + GENERATED_BODY and emit
// <Header>.generated.h (and companion <Header>.gen.cpp in the same directory).
UhtResult RunUhtOnHeader(const std::string& header_path,
                         const std::string& out_generated_h,
                         const std::string& module_name);

} // namespace ooovio
