// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "buffer.hpp"
#include "allocator_core.hpp"
#include "math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>
#include <utility>

intel_npu::vm::Buffer::Buffer(uint8_t* data, size_t size, Permission permission, Ownership ownership)
        : _data(data), _size(size), _permission(permission), _ownership(ownership) {
}

const uint8_t* intel_npu::vm::Buffer::getData() const {
    return _data;
}

size_t intel_npu::vm::Buffer::getSize() const {
    return _size;
}

intel_npu::vm::Permission intel_npu::vm::Buffer::getPermission() const {
    return _permission;
}

intel_npu::vm::Ownership intel_npu::vm::Buffer::getOwnership() const {
    return _ownership;
}

void intel_npu::vm::Buffer::readData(size_t offset, uint8_t* data, size_t size) const {
    if (size == 0) {
        return;
    }
    if (_data == nullptr) {
        throw std::runtime_error("Buffer data pointer is null");
    }
    if (_permission != Permission::ReadWrite && _permission != Permission::Read) {
        throw std::runtime_error("Buffer does not have read permission");
    }
    if (offset > _size || size > _size - offset) {
        throw std::out_of_range("Read exceeds buffer bounds");
    }
    std::memcpy(data, std::next(_data, static_cast<std::ptrdiff_t>(offset)), size);
}

void intel_npu::vm::Buffer::writeData(size_t offset, const uint8_t* data, size_t size) {
    // std::memcpy takes size_t, so copies whose size does not fit in size_t cannot be performed on this host.
    static_assert(sizeof(size_t) >= sizeof(int64_t), "Bytecode buffer copies require a 64-bit size_t");
    if (size == 0) {
        return;
    }
    if (_data == nullptr) {
        throw std::runtime_error("Buffer data pointer is null");
    }
    if (_permission != Permission::ReadWrite) {
        throw std::runtime_error("Buffer does not have write permission");
    }
    if (offset > _size || size > _size - offset) {
        throw std::out_of_range("Write exceeds buffer bounds");
    }
    std::memcpy(std::next(_data, static_cast<std::ptrdiff_t>(offset)), data, size);
}

void intel_npu::vm::Buffer::copyDataFrom(const Buffer& source) {
    if (_permission != Permission::ReadWrite) {
        throw std::runtime_error("Destination buffer does not have write permission");
    }
    if (source._permission != Permission::ReadWrite && source._permission != Permission::Read) {
        throw std::runtime_error("Source buffer does not have read permission");
    }
    if (_size != source._size) {
        throw std::invalid_argument("Buffer copy requires equal buffer sizes");
    }
    if (_size == 0) {
        return;
    }
    if (_data == nullptr || source._data == nullptr) {
        throw std::runtime_error("Buffer data pointer is null");
    }
    std::memmove(_data, source._data, _size);
}

intel_npu::vm::BufferHandle intel_npu::vm::BufferManager::BufferHandleManager::getNextHandle() {
    return ++_lastHandle;
}

intel_npu::vm::BufferHandle intel_npu::vm::BufferManager::generateBufferHandle() {
    return _handleManager.getNextHandle();
}

void intel_npu::vm::BufferManager::deallocateOwnedBuffers() noexcept {
    if (!_allocator) {
        return;  // moved-from manager: _buffers is empty, nothing to free
    }
    for (auto& entry : _buffers) {
        auto& buffer = entry.second;
        if (buffer.getOwnership() == Ownership::Owned) {
            _allocator.deallocate(Block{buffer.rawData(), buffer.getSize()});
        }
    }
}

void intel_npu::vm::BufferManager::recycle() noexcept {
    // Free the Owned-buffer storage, then let the allocator reclaim its pool (see recycle() in buffer.hpp).
    deallocateOwnedBuffers();
    if (_allocator) {
        _allocator.recycle();
    }
    _buffers.clear();
    _derivedBuffers.clear();
    _currentMemorySize = 0;
}

intel_npu::vm::BufferManager::BufferManager(size_t maximumMemorySize, AnyAllocator allocator)
        : _maximumMemorySize(maximumMemorySize), _allocator(std::move(allocator)) {
    if (!_allocator) {
        throw std::invalid_argument("BufferManager: allocator must not be null");
    }
}

intel_npu::vm::BufferManager& intel_npu::vm::BufferManager::operator=(BufferManager&& other) noexcept {
    if (this != &other) {
        // Free our current Owned buffers before overwriting members: deallocateOwnedBuffers() reads the
        // current _allocator/_buffers, so it must run before _allocator is moved out.
        deallocateOwnedBuffers();
        _maximumMemorySize = other._maximumMemorySize;
        _currentMemorySize = other._currentMemorySize;
        _handleManager = other._handleManager;
        _allocator = std::move(other._allocator);
        // Moving the maps destroys the just-freed view entries (no double free) and adopts other's buffers.
        _buffers = std::move(other._buffers);
        _derivedBuffers = std::move(other._derivedBuffers);
    }
    return *this;
}

intel_npu::vm::BufferManager::~BufferManager() {
    // Free the storage of any Owned buffers still held (see deallocateOwnedBuffers).
    deallocateOwnedBuffers();
}

intel_npu::vm::BufferHandle intel_npu::vm::BufferManager::create(size_t size, Permission permission,
                                                                 bool zeroInitialized) {
    if (size == 0) {
        throw std::invalid_argument("Buffer size must be greater than 0");
    }
    if (size > _maximumMemorySize || _currentMemorySize > _maximumMemorySize - size) {
        throw std::bad_alloc();
    }

    const auto block = _allocator.allocate(size);
    if (!block) {
        throw std::bad_alloc();
    }

    // By default, owned buffers are zero-initialized so recycled memory never exposes bytes from a previous execution.
    // Zeroing out the allocated memory causes significant performance overhead for large buffers.
    // Callers may opt out (zeroInitialized=true) only when the buffer is guaranteed to be initialized
    if (!zeroInitialized) {
        std::memset(block.ptr, 0, block.size);
    }

    const auto bufferHandle = generateBufferHandle();
    try {
        _buffers.emplace(bufferHandle, Buffer(block.ptr, block.size, permission, Ownership::Owned));
    } catch (...) {
        _allocator.deallocate(block);
        throw;
    }
    _currentMemorySize += size;
    return bufferHandle;
}

intel_npu::vm::BufferHandle intel_npu::vm::BufferManager::createFromMemory(uint8_t* externalData, size_t size,
                                                                           Permission permission) {
    if (externalData == nullptr) {
        throw std::invalid_argument("External data pointer cannot be null");
    }
    if (size == 0) {
        throw std::invalid_argument("Buffer size must be greater than 0");
    }
    const auto handle = generateBufferHandle();
    _buffers.emplace(handle, Buffer(externalData, size, permission, Ownership::Unowned));
    return handle;
}

intel_npu::vm::BufferHandle intel_npu::vm::BufferManager::createFromBuffer(intel_npu::vm::BufferHandle handle,
                                                                           size_t offset, size_t size) {
    auto& buffer = this->getBuffer(handle);
    const auto bufferSize = buffer.getSize();
    if (offset > bufferSize || size > bufferSize - offset) {
        throw std::out_of_range("Requested offset and size exceeds buffer bounds");
    }
    const auto newData = std::next(buffer.rawData(), static_cast<std::ptrdiff_t>(offset));
    const auto newHandle = generateBufferHandle();
    _buffers.emplace(newHandle, Buffer(newData, size, buffer.getPermission(), Ownership::Unowned));
    _derivedBuffers[handle].push_back(newHandle);
    return newHandle;
}

void intel_npu::vm::BufferManager::deleteBuffer(intel_npu::vm::BufferHandle handle) {
    // Recursively delete all buffers derived from this one via createFromBuffer.
    // Children that were already explicitly deleted are skipped.
    auto childrenIt = _derivedBuffers.find(handle);
    if (childrenIt != _derivedBuffers.end()) {
        // Copy the children list before iterating, as each recursive call modifies _derivedBuffers
        const auto children = childrenIt->second;
        for (const auto child : children) {
            if (exists(child)) {
                deleteBuffer(child);
            }
        }
        _derivedBuffers.erase(handle);
    }

    auto& buffer = this->getBuffer(handle);
    if (buffer.getOwnership() == Ownership::Owned) {
        _currentMemorySize -= buffer.getSize();
        _allocator.deallocate(Block{buffer.rawData(), buffer.getSize()});
    }
    _buffers.erase(handle);
}

bool intel_npu::vm::BufferManager::exists(intel_npu::vm::BufferHandle handle) const {
    return _buffers.find(handle) != _buffers.end();
}

intel_npu::vm::Buffer& intel_npu::vm::BufferManager::getBuffer(intel_npu::vm::BufferHandle handle) {
    return const_cast<Buffer&>(std::as_const(*this).getBuffer(handle));
}

const intel_npu::vm::Buffer& intel_npu::vm::BufferManager::getBuffer(intel_npu::vm::BufferHandle handle) const {
    auto it = _buffers.find(handle);
    if (it == _buffers.end()) {
        throw std::invalid_argument("Invalid buffer handle");
    }
    return it->second;
}

size_t intel_npu::vm::BufferManager::getCurrentMemorySize() const {
    return _currentMemorySize;
}

bool intel_npu::vm::BufferManager::findParentHandle(intel_npu::vm::BufferHandle handle,
                                                     intel_npu::vm::BufferHandle& parentHandle) const {
    for (const auto& entry : _derivedBuffers) {
        const auto& children = entry.second;
        if (std::find(children.begin(), children.end(), handle) != children.end()) {
            parentHandle = entry.first;
            return true;
        }
    }
    return false;
}

void intel_npu::vm::BufferManager::collectDescendants(intel_npu::vm::BufferHandle handle,
                                                      std::vector<BufferHandle>& descendants) const {
    const auto it = _derivedBuffers.find(handle);
    if (it == _derivedBuffers.end()) {
        return;
    }
    for (const auto child : it->second) {
        descendants.push_back(child);
        collectDescendants(child, descendants);
    }
}

void intel_npu::vm::BufferManager::resize(intel_npu::vm::BufferHandle handle, size_t size) {
    if (size == 0) {
        throw std::invalid_argument("Buffer size must be greater than 0");
    }

    auto& buffer = this->getBuffer(handle);
    const size_t oldSize = buffer.getSize();
    if (size < oldSize) {
        throw std::out_of_range("Resizing to a smaller size is not supported");
    }
    if (size == oldSize) {
        return;
    }

    // Growing a handle while keeping its numeric value unchanged is what lets every alias of that handle
    // (any register, or a derived view already carved via createFromBuffer) observe the larger buffer without
    // this function knowing where those aliases live. The three cases below all preserve handle identity;
    // they differ only in where the replacement bytes come from and whether the old storage is ours to free.
    bool growingExternalInPlace = false;
    if (buffer.getOwnership() != Ownership::Owned) {
        // Derived (subview) buffer: it has no storage of its own, so growing it means widening the view onto
        // its parent's backing, after recursively ensuring the parent (and its own ancestors, if any) has room.
        // The recursive resize() below, once it reaches the owning allocation, rebases every transitive
        // descendant's _data pointer (including this one), so buffer._data is already correct by the time we
        // get here -- only this view's _size needs to grow.
        BufferHandle parentHandle{};
        if (findParentHandle(handle, parentHandle)) {
            auto& parentBuffer = this->getBuffer(parentHandle);
            const auto offsetWithinParent = static_cast<uint64_t>(buffer.rawData() - parentBuffer.rawData());
            uint64_t requiredParentSize = size;
            if (!checkedAddProduct(offsetWithinParent, 1, requiredParentSize)) {
                throw std::overflow_error("Buffer resize required size overflows");
            }
            if (parentBuffer.getSize() < requiredParentSize) {
                resize(parentHandle, static_cast<size_t>(requiredParentSize));
            }
            buffer._size = size;
            return;
        }
        // No parent: this is external/foreign memory registered via createFromMemory (e.g. a user-supplied
        // input/output tensor). The caller's memory genuinely cannot be reallocated, but the handle itself can
        // still be transplanted onto a fresh VM-owned allocation in place, preserving its numeric identity.
        // The original external bytes are copied in below; the original pointer is left untouched and must NOT
        // be freed, since the VM never allocated it. From this point on the handle behaves like any other
        // owned buffer (including being freed on deleteBuffer/recycle/teardown).
        growingExternalInPlace = true;
    }

    if (growingExternalInPlace) {
        if (size > _maximumMemorySize || _currentMemorySize > _maximumMemorySize - size) {
            throw std::bad_alloc();
        }
    } else if (size > _maximumMemorySize || oldSize > _maximumMemorySize - (size - oldSize)) {
        throw std::bad_alloc();
    }

    const auto newBlock = _allocator.allocate(size);
    if (!newBlock) {
        throw std::bad_alloc();
    }

    std::memcpy(newBlock.ptr, buffer.getData(), oldSize);

    std::vector<BufferHandle> descendants;
    collectDescendants(handle, descendants);

    uint8_t* const oldData = buffer.rawData();
    if (!growingExternalInPlace) {
        _allocator.deallocate(Block{oldData, oldSize});
    }

    buffer._data = newBlock.ptr;
    buffer._size = newBlock.size;
    if (growingExternalInPlace) {
        buffer._ownership = Ownership::Owned;
    }

    for (const auto derivedHandle : descendants) {
        auto derivedItBuffer = _buffers.find(derivedHandle);
        if (derivedItBuffer == _buffers.end()) {
            continue;
        }
        auto& derivedBuffer = derivedItBuffer->second;
        const uint8_t* oldDerivedData = derivedBuffer._data;
        const ptrdiff_t offset = oldDerivedData - oldData;
        derivedBuffer._data = std::next(newBlock.ptr, offset);
    }

    // External memory was never counted against the budget (createFromMemory does not charge it), so the full
    // new size is added rather than the owned-growth delta.
    _currentMemorySize = growingExternalInPlace ? _currentMemorySize + size : _currentMemorySize - oldSize + size;
}
