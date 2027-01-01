#pragma once

#include "ray.cuh"
#include "material.cuh"
#include "intersection.cuh"
#include "matrices.cuh"

enum ShapeType {
	SPHERE,
	PLANE,
	CUBE,
	CYLINDER,
	MESH
};

struct GpuTriangle {
	float p1[3];
	float p2[3];
	float p3[3];
	float e1[3];
	float e2[3];
	float normal[3];
};

struct BvhNode {
	float boundsMin[3];
	float boundsMax[3];
	int left;
	int right;
	int start;
	int count;
};

#define BVH_LEAF_SIZE 4
#define BVH_STACK_SIZE 64

struct Shape {
	ShapeType type;
	Material mat;
	Matrix4x4 transform;
	Matrix4x4 inverse;
	Matrix4x4 inv_transpose;
	float minimum, maximum;
	bool closed;
	int triangleOffset;
	int triangleCount;
	GpuTriangle* triangles;
	float boundsMin[3];
	float boundsMax[3];
	BvhNode* bvh;
	int* triangleIndices;
	int bvhOffset;
	int bvhCount;
	int indexOffset;
	bool hasWorldBounds;
	float worldMin[3];
	float worldMax[3];

	__host__ __device__
		Shape() :
		type(SPHERE),
		minimum(-INFINITY),
		maximum(INFINITY),
		closed(false),
		triangleOffset(0),
		triangleCount(0),
		triangles(nullptr),
		bvh(nullptr),
		triangleIndices(nullptr),
		bvhOffset(0),
		bvhCount(0),
		indexOffset(0),
		hasWorldBounds(false)
	{
		boundsMin[0] = boundsMin[1] = boundsMin[2] = 0.0f;
		boundsMax[0] = boundsMax[1] = boundsMax[2] = 0.0f;
		worldMin[0] = worldMin[1] = worldMin[2] = 0.0f;
		worldMax[0] = worldMax[1] = worldMax[2] = 0.0f;
	}
};

// transform ray by 4x4 matrix (world->object)
__host__ __device__
inline Ray TransformRayBy(const Ray& r, const Matrix4x4& inv) {
	Entity newOrigin = MultiplyMatrixEntity(inv, r.origin);     // implement MultiplyMatrixEntity(mat, entity)
	Entity newDir = MultiplyMatrixEntity(inv, r.direction);
	return Ray(newOrigin, newDir);
}

__host__ __device__
inline float SphereIntersect(const Ray& ray) {
	// Transformed rays for large, flattened spheres produce local origins and
	// directions in the thousands. Float32 discriminants lose the hit there, so
	// the quadratic is solved in double precision.
	Entity sphere_to_ray = Subtract(ray.origin, CreatePoint(0.0f, 0.0f, 0.0f));
	const double dx = ray.direction.x;
	const double dy = ray.direction.y;
	const double dz = ray.direction.z;
	const double ox = sphere_to_ray.x;
	const double oy = sphere_to_ray.y;
	const double oz = sphere_to_ray.z;
	const double a = dx * dx + dy * dy + dz * dz;
	const double b = 2.0 * (dx * ox + dy * oy + dz * oz);
	const double c = ox * ox + oy * oy + oz * oz - 1.0;
	const double discriminant = b * b - 4.0 * a * c;

	if (discriminant < 0.0 || a == 0.0)
		return -1.0f;
	const double sqrtD = sqrt(discriminant);
	const double t1 = (-b - sqrtD) / (2.0 * a);
	const double t2 = (-b + sqrtD) / (2.0 * a);

	// Return closest positive t value
	if (t1 >= 0.0) return static_cast<float>(t1);
	if (t2 >= 0.0) return static_cast<float>(t2);
	return -1.0f;
}

__host__ __device__
inline Entity SphereNormalAt(const Entity& point) {
	return Normalize(Subtract(point, CreatePoint(0.0f, 0.0f, 0.0f)));
}

__host__ __device__
inline float PlaneIntersect(const Ray& ray) {
	if (fabs(ray.direction.y) < 1e-6)
		return -1.0f;
	float t = -ray.origin.y / ray.direction.y;
	return (t >= 0) ? t : -1.0f;
}

__host__ __device__
inline Entity PlaneNormalAt(const Entity& point) {
	return CreateVector(0.0f, 1.0f, 0.0f);
}

__host__ __device__
inline float CubeIntersect(const Ray& ray) {
	auto checkAxis = [](float origin, float direction) {
		float tmin, tmax;
		float t1 = (-1 - origin) / direction;
		float t2 = (1 - origin) / direction;
		if (t1 > t2) {
			float temp = t1;
			t1 = t2;
			t2 = temp;
		}
		tmin = t1;
		tmax = t2;
		struct { float first; float second; } result;
		result.first = tmin;
		result.second = tmax;
		return result;
		};

	auto x = checkAxis(ray.origin.x, ray.direction.x);
	auto y = checkAxis(ray.origin.y, ray.direction.y);
	auto z = checkAxis(ray.origin.z, ray.direction.z);

	float tmin = fmaxf(fmaxf(x.first, y.first), z.first);
	float tmax = fminf(fminf(x.second, y.second), z.second);
	if (tmin > tmax) return -1.0f;
	return tmin;
}

__host__ __device__
inline Entity CubeNormalAt(const Entity& point) {
	float absX = fabsf(point.x);
	float absY = fabsf(point.y);
	float absZ = fabsf(point.z);
	float maxc = fmaxf(fmaxf(absX, absY), absZ);

	if (maxc == absX)
		return CreateVector(point.x, 0.0f, 0.0f);
	else if (maxc == absY)
		return CreateVector(0.0f, point.y, 0.0f);
	else
		return CreateVector(0.0f, 0.0f, point.z);
}


__host__ __device__
inline float CylinderIntersect(const Ray& ray, float minY, float maxY, bool closed)
{
	float a = ray.direction.x * ray.direction.x + ray.direction.z * ray.direction.z;
	if (fabs(a) < 1e-6) 
		return -1.0f;
	
	float b = 2 * (ray.origin.x * ray.direction.x + ray.origin.z * ray.direction.z);
	float c = ray.origin.x * ray.origin.x + ray.origin.z * ray.origin.z - 1;
	float discriminant = b * b - 4 * a * c;
	if(discriminant < 0)
		return -1.0f;

	float t0 = (-b - sqrtf(discriminant)) / (2 * a);
	float t1 = (-b + sqrtf(discriminant)) / (2 * a);

	float y0 = ray.origin.y + t0 * ray.direction.y;
	float y1 = ray.origin.y + t1 * ray.direction.y;

	if (y0 < minY && y1 < minY)	return -1.0f;
	if (y0 > maxY && y1 > maxY)	return -1.0f;

	return (t0 > 0) ? t0 : ((t1 > 0) ? t1 : -1.0f);
}

__host__ __device__
inline Entity CylinderNormalAt(const Entity& point) {
	return CreateVector(point.x, 0.0f, point.z);
}

__host__ __device__
inline bool LocalHitToWorldT(const Shape& shape, const Ray& worldRay, const Ray& localRay, float localT, float& worldT) {
	// Intersection tests run in object space, where a transformed direction is
	// not unit length. Convert the local hit back to a world-space distance so
	// non-uniform scales such as the flattened floor and wall spheres stay consistent.
	Entity localPoint = localRay.Position_At_t(localT);
	Entity worldPoint = MultiplyMatrixEntity(shape.transform, localPoint);
	Entity delta = Subtract(worldPoint, worldRay.origin);
	worldT = DotProduct(delta, worldRay.direction);
	return worldT > 0.0f;
}

__host__ __device__
inline void AddWorldHit(const Shape& shape, const Ray& worldRay, const Ray& localRay, int index, float localT, Intersection* out, int maxOut, int& count, int triangleIndex = -1, float u = 0.0f, float v = 0.0f) {
	if (count >= maxOut) {
		return;
	}
	float worldT = 0.0f;
	if (!LocalHitToWorldT(shape, worldRay, localRay, localT, worldT)) {
		return;
	}
	Intersection hit(worldT, index, triangleIndex);
	hit.u = u;
	hit.v = v;
	out[count++] = hit;
}

__host__ __device__
inline void MakeInvDirection(const Ray& ray, float invDir[3]) {
	invDir[0] = (fabsf(ray.direction.x) < 1e-8f) ? 1.0e8f : (1.0f / ray.direction.x);
	invDir[1] = (fabsf(ray.direction.y) < 1e-8f) ? 1.0e8f : (1.0f / ray.direction.y);
	invDir[2] = (fabsf(ray.direction.z) < 1e-8f) ? 1.0e8f : (1.0f / ray.direction.z);
}

__host__ __device__
inline bool IntersectsBoxInv(const float boundsMin[3], const float boundsMax[3], const Entity& origin, const float invDir[3], float& tmin, float& tmax) {
	const float tx1 = (boundsMin[0] - origin.x) * invDir[0];
	const float tx2 = (boundsMax[0] - origin.x) * invDir[0];
	const float ty1 = (boundsMin[1] - origin.y) * invDir[1];
	const float ty2 = (boundsMax[1] - origin.y) * invDir[1];
	const float tz1 = (boundsMin[2] - origin.z) * invDir[2];
	const float tz2 = (boundsMax[2] - origin.z) * invDir[2];
	tmin = fmaxf(fmaxf(fminf(tx1, tx2), fminf(ty1, ty2)), fminf(tz1, tz2));
	tmax = fminf(fminf(fmaxf(tx1, tx2), fmaxf(ty1, ty2)), fmaxf(tz1, tz2));
	return tmin <= tmax;
}

__host__ __device__
inline bool IntersectsBoxBounds(const float boundsMin[3], const float boundsMax[3], const Ray& localRay, float& tmin, float& tmax) {
	float invDir[3];
	MakeInvDirection(localRay, invDir);
	return IntersectsBoxInv(boundsMin, boundsMax, localRay.origin, invDir, tmin, tmax);
}

__host__ __device__
inline bool IntersectsBox(const Shape& shape, const Ray& localRay) {
	float tmin = 0.0f;
	float tmax = 0.0f;
	return IntersectsBoxBounds(shape.boundsMin, shape.boundsMax, localRay, tmin, tmax) && tmax >= 0.0f;
}

__host__ __device__
inline bool MissWorldBounds(const Shape& shape, const Ray& worldRay) {
	if (!shape.hasWorldBounds) {
		return false;
	}
	float tmin = 0.0f;
	float tmax = 0.0f;
	return !IntersectsBoxBounds(shape.worldMin, shape.worldMax, worldRay, tmin, tmax) || tmax < 0.0f;
}

__host__ __device__
inline bool IntersectTriangle(const GpuTriangle& triangle, const Ray& localRay, float& t, float& u, float& v) {
	const Entity e1 = CreateVector(triangle.e1[0], triangle.e1[1], triangle.e1[2]);
	const Entity e2 = CreateVector(triangle.e2[0], triangle.e2[1], triangle.e2[2]);
	const Entity p1 = CreatePoint(triangle.p1[0], triangle.p1[1], triangle.p1[2]);
	const Entity dirCrossE2 = CrossProduct(localRay.direction, e2);
	const float det = DotProduct(e1, dirCrossE2);
	if (fabsf(det) < 1e-5f) {
		return false;
	}

	const float f = 1.0f / det;
	const Entity p1ToOrigin = localRay.origin - p1;
	u = f * DotProduct(p1ToOrigin, dirCrossE2);
	if (u <= 0.0f || u >= 1.0f) {
		return false;
	}

	const Entity originCrossE1 = CrossProduct(p1ToOrigin, e1);
	v = f * DotProduct(localRay.direction, originCrossE1);
	if (v <= 0.0f || (u + v) >= 1.0f) {
		return false;
	}

	t = f * DotProduct(e2, originCrossE1);
	return true;
}

__host__ __device__
inline int MeshTriangleIndex(const Shape& shape, int localIndex) {
	if (shape.triangleIndices != nullptr) {
		return shape.triangleIndices[shape.indexOffset + localIndex];
	}
	return localIndex;
}

__host__ __device__
inline void ConsiderMeshHit(const Shape& shape, const Ray& worldRay, const Ray& localRay, int shapeIndex, int triangleIndex, float t, float u, float v, Intersection* out, int maxOut, int& count, bool closestOnly, bool anyHit, float maxWorldT, Intersection& closest, float& closestLocalT) {
	float worldT = 0.0f;
	if (!LocalHitToWorldT(shape, worldRay, localRay, t, worldT) || worldT <= 0.0f) {
		return;
	}
	if (anyHit) {
		if (worldT > 0.007f && worldT < maxWorldT) {
			closest = Intersection(worldT, shapeIndex, triangleIndex);
			closest.u = u;
			closest.v = v;
			closestLocalT = t;
		}
		return;
	}
	if (closestOnly) {
		if (closest.t < 0.0f || worldT < closest.t) {
			closest = Intersection(worldT, shapeIndex, triangleIndex);
			closest.u = u;
			closest.v = v;
			closestLocalT = t;
		}
		return;
	}
	AddWorldHit(shape, worldRay, localRay, shapeIndex, t, out, maxOut, count, triangleIndex, u, v);
}

__host__ __device__
inline void IntersectMeshRange(const Shape& shape, const Ray& localRay, int start, int count, const Ray& worldRay, int shapeIndex, Intersection* out, int maxOut, int& hitCount, bool closestOnly, bool anyHit, float maxWorldT, Intersection& closest, float& closestLocalT) {
	for (int i = 0; i < count; ++i) {
		const int triangleIndex = MeshTriangleIndex(shape, start + i);
		float t = 0.0f, u = 0.0f, v = 0.0f;
		if (!IntersectTriangle(shape.triangles[shape.triangleOffset + triangleIndex], localRay, t, u, v)) {
			continue;
		}
		ConsiderMeshHit(shape, worldRay, localRay, shapeIndex, triangleIndex, t, u, v, out, maxOut, hitCount, closestOnly, anyHit, maxWorldT, closest, closestLocalT);
		if (anyHit && closest.t > 0.0f) {
			return;
		}
	}
}

__host__ __device__
inline void TraverseMeshBvh(const Shape& shape, const Ray& worldRay, const Ray& localRay, int shapeIndex, Intersection* out, int maxOut, int& hitCount, bool closestOnly, bool anyHit, float maxWorldT, Intersection& closest, float& closestLocalT) {
	if (shape.bvh == nullptr || shape.bvhCount <= 0) {
		IntersectMeshRange(shape, localRay, 0, shape.triangleCount, worldRay, shapeIndex, out, maxOut, hitCount, closestOnly, anyHit, maxWorldT, closest, closestLocalT);
		return;
	}

	float invDir[3];
	MakeInvDirection(localRay, invDir);
	int stack[BVH_STACK_SIZE];
	int stackSize = 0;
	stack[stackSize++] = 0;
	while (stackSize > 0) {
		const int nodeIndex = stack[--stackSize];
		const BvhNode& node = shape.bvh[shape.bvhOffset + nodeIndex];
		float tmin = 0.0f;
		float tmax = 0.0f;
		if (!IntersectsBoxInv(node.boundsMin, node.boundsMax, localRay.origin, invDir, tmin, tmax)) {
			continue;
		}
		if (closestLocalT > 0.0f && tmin > closestLocalT) {
			continue;
		}
		if (node.count > 0) {
			IntersectMeshRange(shape, localRay, node.start, node.count, worldRay, shapeIndex, out, maxOut, hitCount, closestOnly, anyHit, maxWorldT, closest, closestLocalT);
			if (anyHit && closest.t > 0.0f) {
				return;
			}
			if (!closestOnly && !anyHit && hitCount >= maxOut) {
				return;
			}
		}
		else {
			if (stackSize + 2 <= BVH_STACK_SIZE) {
				const BvhNode& left = shape.bvh[shape.bvhOffset + node.left];
				const BvhNode& right = shape.bvh[shape.bvhOffset + node.right];
				float leftMin = 0.0f, leftMax = 0.0f, rightMin = 0.0f, rightMax = 0.0f;
				const bool hitLeft = IntersectsBoxInv(left.boundsMin, left.boundsMax, localRay.origin, invDir, leftMin, leftMax);
				const bool hitRight = IntersectsBoxInv(right.boundsMin, right.boundsMax, localRay.origin, invDir, rightMin, rightMax);
				if (hitLeft && hitRight) {
					if (leftMin < rightMin) {
						stack[stackSize++] = node.right;
						stack[stackSize++] = node.left;
					}
					else {
						stack[stackSize++] = node.left;
						stack[stackSize++] = node.right;
					}
				}
				else if (hitLeft) {
					stack[stackSize++] = node.left;
				}
				else if (hitRight) {
					stack[stackSize++] = node.right;
				}
			}
		}
	}
}

__host__ __device__
inline int IntersectMeshAll(const Shape& shape, const Ray& worldRay, const Ray& localRay, int index, Intersection* out, int maxOut) {
	int count = 0;
	if (shape.triangles == nullptr || shape.triangleCount <= 0 || MissWorldBounds(shape, worldRay) || !IntersectsBox(shape, localRay)) {
		return 0;
	}

	Intersection closest(-1.0f, -1);
	float closestLocalT = -1.0f;
	const bool closestOnly = shape.mat.transparency <= 0.0f;
	TraverseMeshBvh(shape, worldRay, localRay, index, out, maxOut, count, closestOnly, false, 1.0e30f, closest, closestLocalT);
	if (closestOnly && closest.t > 0.0f && count < maxOut) {
		out[count++] = closest;
	}
	return count;
}

__host__ __device__
inline Intersection IntersectMeshClosest(const Shape& shape, const Ray& worldRay, int index) {
	Intersection closest(-1.0f, -1);
	if (MissWorldBounds(shape, worldRay)) {
		return closest;
	}
	Ray localRay = TransformRayBy(worldRay, shape.inverse);
	if (shape.triangles == nullptr || shape.triangleCount <= 0 || !IntersectsBox(shape, localRay)) {
		return closest;
	}
	int count = 0;
	float closestLocalT = -1.0f;
	TraverseMeshBvh(shape, worldRay, localRay, index, nullptr, 0, count, true, false, 1.0e30f, closest, closestLocalT);
	return closest;
}

__host__ __device__
inline bool MeshOccluded(const Shape& shape, const Ray& worldRay, float maxWorldT) {
	if (MissWorldBounds(shape, worldRay)) {
		return false;
	}
	Ray localRay = TransformRayBy(worldRay, shape.inverse);
	Intersection closest(-1.0f, -1);
	if (shape.triangles == nullptr || shape.triangleCount <= 0 || !IntersectsBox(shape, localRay)) {
		return false;
	}
	int count = 0;
	float closestLocalT = -1.0f;
	TraverseMeshBvh(shape, worldRay, localRay, 0, nullptr, 0, count, false, true, maxWorldT, closest, closestLocalT);
	return closest.t > 0.007f && closest.t < maxWorldT;
}

__host__ __device__
inline int IntersectShapeAll(const Shape& shape, const Ray& worldRay, int index, Intersection* out, int maxOut) {
	if (MissWorldBounds(shape, worldRay)) {
		return 0;
	}
	Ray localRay = TransformRayBy(worldRay, shape.inverse);
	int count = 0;

	if (shape.type == SPHERE) {
		Entity sphere_to_ray = Subtract(localRay.origin, CreatePoint(0.0f, 0.0f, 0.0f));
		const double dx = localRay.direction.x;
		const double dy = localRay.direction.y;
		const double dz = localRay.direction.z;
		const double ox = sphere_to_ray.x;
		const double oy = sphere_to_ray.y;
		const double oz = sphere_to_ray.z;
		const double a = dx * dx + dy * dy + dz * dz;
		const double b = 2.0 * (dx * ox + dy * oy + dz * oz);
		const double c = ox * ox + oy * oy + oz * oz - 1.0;
		const double discriminant = b * b - 4.0 * a * c;
		if (discriminant >= 0.0 && a != 0.0) {
			const double sqrtD = sqrt(discriminant);
			const float t1 = static_cast<float>((-b - sqrtD) / (2.0 * a));
			const float t2 = static_cast<float>((-b + sqrtD) / (2.0 * a));
			AddWorldHit(shape, worldRay, localRay, index, t1, out, maxOut, count);
			if (fabsf(t2 - t1) > 1e-6f) {
				AddWorldHit(shape, worldRay, localRay, index, t2, out, maxOut, count);
			}
		}
	}
	else if (shape.type == PLANE) {
		const float t = PlaneIntersect(localRay);
		if (t > 0.0f) {
			AddWorldHit(shape, worldRay, localRay, index, t, out, maxOut, count);
		}
	}
	else if (shape.type == CUBE) {
		auto checkAxis = [](float origin, float direction) {
			float t1 = (-1.0f - origin) / direction;
			float t2 = (1.0f - origin) / direction;
			if (t1 > t2) {
				const float temp = t1;
				t1 = t2;
				t2 = temp;
			}
			struct { float first; float second; } result;
			result.first = t1;
			result.second = t2;
			return result;
		};
		const auto x = checkAxis(localRay.origin.x, localRay.direction.x);
		const auto y = checkAxis(localRay.origin.y, localRay.direction.y);
		const auto z = checkAxis(localRay.origin.z, localRay.direction.z);
		const float tmin = fmaxf(fmaxf(x.first, y.first), z.first);
		const float tmax = fminf(fminf(x.second, y.second), z.second);
		if (tmin <= tmax) {
			AddWorldHit(shape, worldRay, localRay, index, tmin, out, maxOut, count);
			if (fabsf(tmax - tmin) > 1e-6f) {
				AddWorldHit(shape, worldRay, localRay, index, tmax, out, maxOut, count);
			}
		}
	}
	else if (shape.type == MESH) {
		return IntersectMeshAll(shape, worldRay, localRay, index, out, maxOut);
	}
	else if (shape.type == CYLINDER) {
		const float a = localRay.direction.x * localRay.direction.x + localRay.direction.z * localRay.direction.z;
		if (fabsf(a) >= 1e-6f) {
			const float b = 2.0f * (localRay.origin.x * localRay.direction.x + localRay.origin.z * localRay.direction.z);
			const float c = localRay.origin.x * localRay.origin.x + localRay.origin.z * localRay.origin.z - 1.0f;
			const float discriminant = b * b - 4.0f * a * c;
			if (discriminant >= 0.0f) {
				float t0 = (-b - sqrtf(discriminant)) / (2.0f * a);
				float t1 = (-b + sqrtf(discriminant)) / (2.0f * a);
				if (t0 > t1) {
					const float temp = t0;
					t0 = t1;
					t1 = temp;
				}
				const float y0 = localRay.origin.y + t0 * localRay.direction.y;
				const float y1 = localRay.origin.y + t1 * localRay.direction.y;
				if (y0 > shape.minimum && y0 < shape.maximum) {
					AddWorldHit(shape, worldRay, localRay, index, t0, out, maxOut, count);
				}
				if (y1 > shape.minimum && y1 < shape.maximum) {
					AddWorldHit(shape, worldRay, localRay, index, t1, out, maxOut, count);
				}
			}
		}
		if (shape.closed && fabsf(localRay.direction.y) >= 1e-6f) {
			const float tMin = (shape.minimum - localRay.origin.y) / localRay.direction.y;
			const float xMin = localRay.origin.x + tMin * localRay.direction.x;
			const float zMin = localRay.origin.z + tMin * localRay.direction.z;
			if ((xMin * xMin + zMin * zMin) <= 1.0f) {
				AddWorldHit(shape, worldRay, localRay, index, tMin, out, maxOut, count);
			}
			const float tMax = (shape.maximum - localRay.origin.y) / localRay.direction.y;
			const float xMax = localRay.origin.x + tMax * localRay.direction.x;
			const float zMax = localRay.origin.z + tMax * localRay.direction.z;
			if ((xMax * xMax + zMax * zMax) <= 1.0f) {
				AddWorldHit(shape, worldRay, localRay, index, tMax, out, maxOut, count);
			}
		}
	}

	return count;
}

__host__ __device__
inline Intersection IntersectShape(const Shape& shape, const Ray& worldRay, int index) {
	if (MissWorldBounds(shape, worldRay)) {
		return Intersection(-1.0f, -1);
	}
	if (shape.type == MESH) {
		return IntersectMeshClosest(shape, worldRay, index);
	}

	Intersection hits[4];
	const int count = IntersectShapeAll(shape, worldRay, index, hits, 4);
	Intersection closest(-1.0f, -1);
	for (int i = 0; i < count; ++i) {
		if (hits[i].t > 0.0f && (closest.t < 0.0f || hits[i].t < closest.t)) {
			closest = hits[i];
		}
	}
	return closest;
}

// Compute normal at world-space point on shape
__host__ __device__
inline Entity NormalAtShape(const Shape& shape, const Entity& worldPoint, int triangleIndex = -1) {
	// transform point to object space
	Entity objectPoint = MultiplyMatrixEntity(shape.inverse, worldPoint);
	Entity objectNormal;
	switch (shape.type) {
	case SPHERE: objectNormal = Subtract(objectPoint, CreatePoint(0, 0, 0)); break;
	case PLANE:  objectNormal = CreateVector(0, 1, 0); break;
	case CUBE:   objectNormal = CubeNormalAt(objectPoint); break;
	case CYLINDER: objectNormal = CylinderNormalAt(objectPoint); break;
	case MESH:
		if (shape.triangles != nullptr && triangleIndex >= 0 && triangleIndex < shape.triangleCount) {
			const GpuTriangle& triangle = shape.triangles[shape.triangleOffset + triangleIndex];
			objectNormal = CreateVector(triangle.normal[0], triangle.normal[1], triangle.normal[2]);
		}
		else {
			objectNormal = CreateVector(0.0f, 1.0f, 0.0f);
		}
		break;
	default: objectNormal = CreateVector(0, 0, 0); break;
	}
	// transform normal back to world space using inverse-transpose
	Entity worldNormal = MultiplyMatrixEntity(shape.inv_transpose, objectNormal);
	worldNormal.w = 0.0f;
	return Normalize(worldNormal);
}

__host__ __device__
inline Color PatternAtShape(const Shape& shape, const Entity& worldPoint) {
	if (shape.mat.pattern.type == PATTERN_NONE) {
		return shape.mat.color;
	}
	Entity objectPoint = MultiplyMatrixEntity(shape.inverse, worldPoint);
	return PatternAt(shape.mat.pattern, objectPoint);
}