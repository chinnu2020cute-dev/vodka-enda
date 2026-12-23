#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), DescriptorTable(UAV(u0, numDescriptors=2))"
cbuffer Set : register(b0) {
    uint width;
    uint height;
};
ByteAddressBuffer frame_buf : register(t0);
RWTexture2D<uint> words : register(u0);
RWTexture2D<uint> kept : register(u1);

// The title's ray words into a texture of ours, one row taller: the number of the frame they
// are of is at the start of that row (`raw_energy.hlsl` compares it with its own frame's).
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (all(id.xy == 0u)) kept[uint2(0u, height)] = frame_buf.Load(0x180u);
    if (id.x < width && id.y < height) kept[id.xy] = words[id.xy];
}
