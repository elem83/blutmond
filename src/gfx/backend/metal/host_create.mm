#import <Metal/Metal.h>

extern "C" void* onoraMetalCreateDevice(void** queueOut) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        if (queueOut != nullptr) {
            *queueOut = nullptr;
        }
        return nullptr;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queueOut != nullptr) {
        *queueOut = (__bridge void*)queue;
    }
    return (__bridge void*)device;
}

extern "C" void onoraMetalRelease(void* object) {
    if (object != nullptr) {
        [(id)object release];
    }
}
